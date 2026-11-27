"""Async Agentic RL Orchestrator on top of Tinker.

Decouples rollout generation from gradient updates via an asyncio Producer/Consumer
pipeline with bounded policy staleness:
  - Rollout Pool: N concurrent worker coroutines continuously sample groups of G
    trajectories using the latest hot-swapped `SamplingClient` snapshot.
  - Dynamic Filtering: zero-variance groups (all correct or all wrong) are discarded
    immediately, triggering immediate oversampling of the next prompt.
  - Bounded Staleness Gate: groups older than `max_staleness` policy steps are dropped
    before training.
  - Learner Loop: consumes ready groups, builds algorithm-specific `tinker.Datum`s
    (GRPO / PPO / CISPO / GSPO / StableReinforce), runs `forward_backward` +
    `optim_step`, and publishes a fresh `SamplingClient` snapshot every `sync_every` steps.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

from algorithms import ALL_ALGOS, AlgoConfig, AlgoName, compute_group_advantages, trajectory_to_datum
from agentic_math_env import AgenticMathPythonEnv
from env import MathSingleTurnEnv, Trajectory, sample_group
from eval_math import DEFAULT_MODEL, evaluate_benchmark
from rsc_losses import register_rsc_loss


@dataclass
class PolicySnapshot:
    version: int
    sampler: tinker.SamplingClient


@dataclass
class ReadyGroup:
    task_id: str
    policy_version: int
    trajectories: list[Trajectory]
    advantages: list[float]


def load_training_tasks(
    data_dir: Path,
    datasets: list[str],
    min_difficulty: float | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for name in datasets:
        p = data_dir / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"Training dataset not found: {p}")
        with open(p) as f:
            rows = json.load(f)
        for i, row in enumerate(rows):
            if row.get("problem") is None or row.get("answer") is None:
                continue
            if min_difficulty is not None:
                diff = row.get("difficulty")
                if diff is not None and float(diff) < min_difficulty:
                    continue
            tasks.append(
                {
                    "task_id": f"{name}_{i}",
                    "source": name,
                    "problem": row["problem"],
                    "answer": row["answer"],
                    "difficulty": row.get("difficulty"),
                }
            )
    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks


class AsyncTinkerRLTrainer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.algo = AlgoConfig(
            name=args.algo,
            normalize_std=not args.no_std_norm,
            kl_coeff=args.kl_coeff,
            tis_cap=args.tis_cap,
            topk_aux=args.topk_aux,
        )
        self.renderer = Inkling2()
        if args.env == "agentic_python":
            self.env = AgenticMathPythonEnv(max_turns=args.max_turns)
        else:
            self.env = MathSingleTurnEnv(max_tokens=args.max_tokens)
        self.tasks = load_training_tasks(
            Path(args.train_dir),
            args.train_datasets,
            min_difficulty=args.min_difficulty,
            seed=args.seed,
        )
        self.task_cursor = 0
        self.task_lock = asyncio.Lock()

        self.policy: PolicySnapshot | None = None
        self.ready_queue: asyncio.Queue[ReadyGroup] = asyncio.Queue(
            maxsize=max(4, args.groups_per_step * 3)
        )
        self.stop_event = asyncio.Event()

        # Stats for dynamic filtering / staleness tracking
        self.total_groups_sampled = 0
        self.total_groups_skipped_zero_var = 0
        self.total_groups_skipped_stale = 0
        self.total_all_correct = 0
        self.total_all_wrong = 0
        self.recent_unfiltered_rewards: list[float] = []

        self.out_dir = Path(args.out_dir) / args.run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "train_metrics.jsonl"
        self.wandb_run = None

    async def _next_task(self) -> dict[str, Any]:
        async with self.task_lock:
            task = self.tasks[self.task_cursor % len(self.tasks)]
            self.task_cursor += 1
            return task

    async def _rollout_worker(self, worker_id: int) -> None:
        while not self.stop_event.is_set():
            snap = self.policy
            if snap is None:
                await asyncio.sleep(0.1)
                continue

            task = await self._next_task()
            try:
                trajs = await sample_group(
                    sampler=snap.sampler,
                    policy_version=snap.version,
                    renderer=self.renderer,
                    env=self.env,
                    task=task,
                    task_id=task["task_id"],
                    group_size=self.args.group_size,
                    max_tokens=self.args.max_tokens,
                    temperature=self.args.temperature,
                    effort=self.args.effort,
                    max_turns=self.args.max_turns if self.args.env == "agentic_python" else 1,
                    topk_sample_logprobs=self.algo.topk_sample_logprobs,
                )
            except Exception as exc:
                print(f"[worker {worker_id}] sampling error on {task['task_id']}: {exc}")
                await asyncio.sleep(1.0)
                continue

            if self.stop_event.is_set():
                break

            self.total_groups_sampled += 1
            if trajs:
                grp_raw_r = sum(t.reward for t in trajs) / len(trajs)
                self.recent_unfiltered_rewards.append(grp_raw_r)
                if len(self.recent_unfiltered_rewards) > 64:
                    self.recent_unfiltered_rewards = self.recent_unfiltered_rewards[-64:]
            advs = compute_group_advantages(trajs, normalize_std=self.algo.normalize_std)
            if advs is None:
                self.total_groups_skipped_zero_var += 1
                if trajs and all(t.is_correct for t in trajs):
                    self.total_all_correct += 1
                else:
                    self.total_all_wrong += 1
                continue

            item = ReadyGroup(
                task_id=task["task_id"],
                policy_version=snap.version,
                trajectories=trajs,
                advantages=advs,
            )
            # Respect stop_event even if queue is temporarily full
            while not self.stop_event.is_set():
                try:
                    await asyncio.wait_for(self.ready_queue.put(item), timeout=0.5)
                    break
                except asyncio.TimeoutError:
                    continue

    async def _publish_policy(self, tc: tinker.TrainingClient, version: int) -> PolicySnapshot:
        sampler = await tc.save_weights_and_get_sampling_client(
            record_stability_info=self.algo.needs_provenance,
        )
        snap = PolicySnapshot(version=version, sampler=sampler)
        self.policy = snap
        return snap

    async def _run_eval(self, sampler: tinker.SamplingClient, step: int) -> list[dict[str, Any]]:
        eval_dir = Path(self.args.eval_dir)
        summaries: list[dict[str, Any]] = []
        for bench in self.args.eval_benchmarks:
            ds_path = eval_dir / f"{bench}.json"
            if not ds_path.exists():
                continue
            out_file = self.out_dir / f"eval_step{step}_{bench}.json"
            s = await evaluate_benchmark(
                sampler=sampler,
                renderer=self.renderer,
                dataset_path=ds_path,
                limit=self.args.eval_limit,
                max_tokens=self.args.eval_max_tokens,
                temperature=0.0,
                num_samples=1,
                effort=self.args.effort,
                concurrency=self.args.eval_concurrency,
                out_path=out_file,
            )
            summaries.append(s)
            print(
                f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, "
                f"avg_tok={s['avg_tokens']:.0f}, trunc={s['truncated_rate']*100:.1f}%"
            )
        return summaries

    async def run(self) -> None:
        print(
            f"=== Starting Async Tinker RL ===\n"
            f"  run_name={self.args.run_name}\n"
            f"  base_model={self.args.base_model}\n"
            f"  algo={self.algo.name} (loss_fn={self.algo.loss_fn}, provenance={self.algo.needs_provenance})\n"
            f"  train_tasks={len(self.tasks)} from {self.args.train_datasets}\n"
            f"  steps={self.args.steps}, groups/step={self.args.groups_per_step}, "
            f"G={self.args.group_size}, max_tokens={self.args.max_tokens}, effort={self.args.effort}\n"
            f"  workers={self.args.num_workers}, max_staleness={self.args.max_staleness}, lr={self.args.lr}, rank={self.args.rank}"
        )

        service = tinker.ServiceClient()
        custom_loss_handle: tinker.LossHandle | None = None
        if self.algo.is_custom_rsc:
            assert self.algo.rsc_spec is not None
            custom_loss_handle = await register_rsc_loss(service, self.algo.rsc_spec)
            print(
                f"  Registered custom RSC loss: {custom_loss_handle.name} "
                f"(spec={self.algo.rsc_spec})"
            )

        tc = await service.create_lora_training_client(
            base_model=self.args.base_model,
            rank=self.args.rank,
            seed=self.args.seed,
            user_metadata={
                "project": "tinker-math-rl",
                "run_name": self.args.run_name,
                "algo": self.algo.name,
            },
        )
        print(f"  Tinker Console URL: {tc.get_console_url()}")

        if self.args.wandb_project:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=self.args.wandb_project,
                    name=self.args.run_name,
                    config={**vars(self.args), "tinker_console_url": tc.get_console_url()},
                    tags=[self.algo.name, self.args.env, f"tok{self.args.max_tokens}"],
                    reinit="finish_previous",
                )
                print(f"  W&B Run URL: {self.wandb_run.url}")
            except Exception as exc:
                print(f"  [WARN] W&B init failed, continuing without W&B: {exc}")
                self.wandb_run = None

        await self._publish_policy(tc, version=0)

        # Launch async rollout workers
        workers = [
            asyncio.create_task(self._rollout_worker(i))
            for i in range(self.args.num_workers)
        ]

        optim_params = tinker.AdamParams(learning_rate=self.args.lr)
        t_start = time.perf_counter()

        try:
            for step in range(1, self.args.steps + 1):
                step_t0 = time.perf_counter()
                batch_groups: list[ReadyGroup] = []
                current_version = self.policy.version if self.policy else 0

                while len(batch_groups) < self.args.groups_per_step:
                    grp = await self.ready_queue.get()
                    lag = current_version - grp.policy_version
                    if lag > self.args.max_staleness:
                        self.total_groups_skipped_stale += 1
                        continue
                    batch_groups.append(grp)

                datums: list[tinker.Datum] = []
                all_trajs: list[Trajectory] = []
                lags: list[int] = []
                for grp in batch_groups:
                    lags.append(current_version - grp.policy_version)
                    for traj, adv in zip(grp.trajectories, grp.advantages, strict=True):
                        all_trajs.append(traj)
                        d = trajectory_to_datum(traj, adv, self.algo)
                        if d is not None:
                            datums.append(d)

                if not datums:
                    print(f"[step {step}] Empty datum batch, skipping")
                    continue

                # Pipeline forward_backward (native or custom RSC) and optim_step
                if custom_loss_handle is not None:
                    fb_future = tc.forward_backward_custom(datums, custom_loss_handle)
                else:
                    fb_future = tc.forward_backward(
                        datums,
                        self.algo.loss_fn,
                        self.algo.loss_fn_config,
                    )
                opt_future = tc.optim_step(optim_params)
                fb_out = await fb_future
                await opt_future

                if step % self.args.sync_every == 0 or step == self.args.steps:
                    await self._publish_policy(tc, version=step)

                step_dt = time.perf_counter() - step_t0
                filtered_reward = sum(t.reward for t in all_trajs) / max(1, len(all_trajs))
                unfiltered_reward = (
                    sum(self.recent_unfiltered_rewards) / len(self.recent_unfiltered_rewards)
                    if self.recent_unfiltered_rewards
                    else filtered_reward
                )
                mean_tok = sum(t.total_sampled_tokens for t in all_trajs) / max(1, len(all_trajs))
                trunc_rate = sum(1 for t in all_trajs if t.truncated) / max(1, len(all_trajs))
                mean_lag = sum(lags) / max(1, len(lags))

                record: dict[str, Any] = {
                    "step": step,
                    "algo": self.algo.name,
                    "num_datums": len(datums),
                    "mean_reward": round(unfiltered_reward, 4),
                    "filtered_reward": round(filtered_reward, 4),
                    "mean_tokens": round(mean_tok, 1),
                    "trunc_rate": round(trunc_rate, 4),
                    "mean_policy_lag": round(mean_lag, 2),
                    "queue_size": self.ready_queue.qsize(),
                    "groups_sampled": self.total_groups_sampled,
                    "groups_zero_var": self.total_groups_skipped_zero_var,
                    "groups_all_correct": self.total_all_correct,
                    "groups_all_wrong": self.total_all_wrong,
                    "groups_stale": self.total_groups_skipped_stale,
                    "step_time_s": round(step_dt, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "tinker_metrics": {
                        k: float(v) for k, v in (fb_out.metrics or {}).items()
                    },
                }

                print(
                    f"[step {step:02d}/{self.args.steps}] "
                    f"raw_r={unfiltered_reward:.3f} filt_r={filtered_reward:.3f} "
                    f"tok={mean_tok:.0f} trunc={trunc_rate*100:.1f}% "
                    f"lag={mean_lag:.1f} q={self.ready_queue.qsize()} "
                    f"ok/bad={self.total_all_correct}/{self.total_all_wrong} "
                    f"dt={step_dt:.1f}s"
                )

                if (self.args.eval_every > 0 and step % self.args.eval_every == 0) or step == self.args.steps:
                    assert self.policy is not None
                    record["eval"] = await self._run_eval(self.policy.sampler, step)

                with open(self.metrics_path, "a") as f:
                    f.write(json.dumps(record) + "\n")

                if self.wandb_run is not None:
                    wb_payload: dict[str, Any] = {
                        "train/raw_reward": unfiltered_reward,
                        "train/filtered_reward": filtered_reward,
                        "train/mean_tokens": mean_tok,
                        "train/trunc_rate": trunc_rate,
                        "train/policy_lag": mean_lag,
                        "train/queue_size": self.ready_queue.qsize(),
                        "train/groups_sampled": self.total_groups_sampled,
                        "train/groups_all_correct": self.total_all_correct,
                        "train/groups_all_wrong": self.total_all_wrong,
                        "train/step_time_s": step_dt,
                    }
                    for k, v in (fb_out.metrics or {}).items():
                        wb_payload[f"tinker/{k}"] = float(v)
                    for e in record.get("eval", []):
                        b = e["benchmark"]
                        wb_payload[f"eval/{b}_acc"] = e["mean_acc"]
                        wb_payload[f"eval/{b}_tokens"] = e["avg_tokens"]
                        wb_payload[f"eval/{b}_trunc"] = e["truncated_rate"]
                    self.wandb_run.log(wb_payload, step=step)

            # Save final Tinker checkpoint for future eval/reuse
            ckpt_name = f"{self.args.run_name}_final"
            saved = await tc.save_state(ckpt_name)
            print(f"Saved final Tinker checkpoint: {saved}")
            with open(self.out_dir / "run_summary.json", "w") as f:
                json.dump(
                    {
                        "run_name": self.args.run_name,
                        "algo": self.algo.name,
                        "console_url": tc.get_console_url(),
                        "checkpoint": str(saved),
                        "args": vars(self.args),
                    },
                    f,
                    indent=2,
                )
        finally:
            self.stop_event.set()
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if self.wandb_run is not None:
                self.wandb_run.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Async Agentic RL Trainer on Tinker.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--base-model", default=DEFAULT_MODEL)
    p.add_argument(
        "--algo",
        choices=list(ALL_ALGOS),
        default="grpo",
    )
    p.add_argument("--tis-cap", type=float, default=2.0, help="TIS ratio cap for sc_tis/rsc_tis/custom_stable_reinforce.")
    p.add_argument("--topk-aux", type=int, default=4, help="Auxiliary top-k tokens from behavior policy mu for SC/RSC.")
    p.add_argument("--env", choices=["math", "agentic_python"], default="math")
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--train-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/train")
    p.add_argument("--train-datasets", nargs="+", default=["aime", "amc"])
    p.add_argument("--min-difficulty", type=float, default=None)
    p.add_argument("--eval-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/test")
    p.add_argument("--eval-benchmarks", nargs="+", default=["amc23", "aime24", "aime25"])
    p.add_argument("--eval-limit", type=int, default=30)
    p.add_argument("--eval-max-tokens", type=int, default=2048)
    p.add_argument("--eval-concurrency", type=int, default=15)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results/runs")

    # RL hyperparameters
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--groups-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--effort", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--kl-coeff", type=float, default=None)
    p.add_argument("--no-std-norm", action="store_true")

    # Async pipeline knobs
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--sync-every", type=int, default=1)
    p.add_argument("--max-staleness", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="tinker-math-rl", help="W&B project name (empty string disables).")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(AsyncTinkerRLTrainer(parse_args()).run())
