"""Async Agentic RL Orchestrator on top of Tinker (Phase 2 Research Platform).

Features:
  - YAML experiment configs (`--config configs/xxx.yaml`) with full CLI overrides
  - 10 plug-and-play RL algorithms (5 Tinker native + 5 custom SC/RSC/Custom SR)
  - Optimizer selection (`adam` or Tinker's native `dimuon`) + grad clipping
  - LR schedule (`cosine` with linear warmup, or `constant`)
  - Checkpoint resume (`--resume-from tinker://...`) & automatic best-checkpoint saving
    (`save_state` + `save_weights_for_sampler` so best checkpoints are directly sampleable)
  - Online difficulty curriculum (`--online-curriculum`) retiring mastered/hopeless tasks
    and oversampling high-variance goldilocks prompts
  - Single-turn math (`--env math`) and multi-turn `bwrap` Python sandbox (`--env agentic_python`)
    with matching multi-turn held-out evaluation!
  - Native W&B streaming + local JSONL logs for the live dashboard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

from agentic_math_env import AgenticMathPythonEnv
from algorithms import ALL_ALGOS, AlgoConfig, compute_group_advantages, trajectory_to_datum
from coding_env import CodingMultiTurnEnv, CodingSingleTurnEnv, NativeToolCodingEnv, load_code_tasks
from config import apply_yaml_defaults
from curriculum import OnlineTaskCurriculum, WeightedDomainCurriculum, load_math_tasks
from env import MathSingleTurnEnv, Trajectory, run_episode, sample_group
from eval_code import evaluate_code_benchmark
from eval_math import DEFAULT_MODEL, evaluate_benchmark
from fast_quant_env import FastQuantEnv, load_fast_quant_tasks
from ifeval_env import IFEvalEnv, load_ifeval_tasks
from long_context_env import LongContextEnv, load_long_context_tasks
from pi_terminal_env import PiTerminalEnv, load_pi_terminal_tasks
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks
from research_data_env import ResearchDataEnv, load_research_data_tasks
from rsc_losses import register_rsc_loss
from swe_env import MultiFileSWEEnv, load_swe_tasks
from unified_env import UnifiedMultiDomainEnv, load_unified_tasks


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


def compute_scheduled_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    schedule: str = "cosine",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute step learning rate (1-indexed step)."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    if schedule == "constant" or total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_optim_params(
    optimizer_name: str,
    lr: float,
    grad_clip_norm: float = 1.0,
    weight_decay: float = 0.0,
) -> tinker.OptimParams:
    if optimizer_name == "dimuon":
        return tinker.DimuonParams(
            learning_rate=lr,
            grad_clip_norm=grad_clip_norm,
        )
    return tinker.AdamParams(
        learning_rate=lr,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
    )


def parse_effort_probs(raw: str | dict[Any, Any] | None) -> dict[float, float] | None:
    """Parse effort sampling probabilities from JSON string or dict (e.g. {0.0: 0.15, 0.2: 0.55, 0.7: 0.30})."""
    if raw is None or raw == "":
        return None
    obj = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"effort_probs must be a non-empty mapping, got {raw!r}")
    parsed: dict[float, float] = {}
    total = 0.0
    for k, v in obj.items():
        eff = float(k)
        prob = float(v)
        if eff < 0.0 or eff > 0.99:
            raise ValueError(f"Effort level must be in [0.0, 0.99], got {eff}")
        if prob < 0.0:
            raise ValueError(f"Effort probability must be non-negative, got {prob}")
        parsed[eff] = prob
        total += prob
    if total <= 0.0:
        raise ValueError("effort_probs must have positive total probability")
    return {eff: p / total for eff, p in sorted(parsed.items())}


def sample_effort_level(
    effort_probs: dict[float, float] | None,
    default_effort: float | None,
    rng: random.Random,
    *,
    task: dict[str, Any] | None = None,
) -> float | None:
    """Resolve episode/group effort: respect explicit task['effort'], else sample from effort_probs."""
    if task is not None and task.get("effort") is not None:
        return float(task["effort"])
    if not effort_probs:
        return default_effort
    r = rng.random()
    acc = 0.0
    last_eff = default_effort
    for eff, prob in effort_probs.items():
        acc += prob
        last_eff = eff
        if r <= acc:
            return eff
    return last_eff


def apply_length_efficiency_bonus(
    trajs: list[Trajectory],
    *,
    length_bonus: float,
    min_effort: float,
    episode_effort: float | None,
    budget: int,
) -> bool:
    """Apply optional mild length-efficiency bonus to correct rollouts ONLY when effort >= min_effort.

    Gating with `min_effort > 0` (e.g. `0.01`) keeps `effort=0.0` fast-mode answers from being
    compressed into ultra-terse mental jumps that degrade under local 2-3 bit quantization, while
    still cutting high-effort 16K/32K truncation!
    """
    eff_val = float(episode_effort) if episode_effort is not None else 0.0
    if length_bonus <= 0.0 or eff_val < float(min_effort):
        return False
    if not trajs or not any(t.is_correct for t in trajs) or all(t.is_correct for t in trajs):
        return False
    b = float(max(1, budget))
    for t in trajs:
        if t.is_correct:
            eff_frac = max(0.0, 1.0 - float(t.total_sampled_tokens) / b)
            t.reward = float(t.reward) + float(length_bonus) * eff_frac
    return True


async def prune_old_best_checkpoints(
    rest_client: Any,
    saved_best_paths: list[str],
    keep_last_n: int = 1,
) -> list[str]:
    """Delete older intermediate `best_s*` sampler checkpoints via Tinker RestClient.

    Returns the list of paths that were pruned so storage stays well under free quotas.
    """
    keep = max(1, int(keep_last_n))
    pruned: list[str] = []
    while len(saved_best_paths) > keep:
        old_path = saved_best_paths.pop(0)
        try:
            if hasattr(rest_client, "delete_checkpoint_from_tinker_path_async"):
                await rest_client.delete_checkpoint_from_tinker_path_async(old_path)
            elif hasattr(rest_client, "delete_checkpoint_from_tinker_path"):
                fut = rest_client.delete_checkpoint_from_tinker_path(old_path)
                if hasattr(fut, "__await__"):
                    await fut
                elif hasattr(fut, "result"):
                    fut.result()
            pruned.append(old_path)
        except Exception as exc:
            print(f"  [WARN] Failed to prune old checkpoint {old_path}: {exc}")
    return pruned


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
        self.effort_probs = parse_effort_probs(getattr(args, "effort_probs", None))
        self._effort_rng = random.Random(args.seed + 777)
        self.is_coding_env = args.env in ("coding", "agentic_coding", "native_coding")
        self.is_multi_turn = args.env in (
            "agentic_python",
            "agentic_coding",
            "native_coding",
            "swe_agent",
            "real_swe",
            "pi_terminal",
            "research_data",
            "unified",
        )

        if args.env == "agentic_python":
            self.env: Any = AgenticMathPythonEnv(max_turns=args.max_turns)
        elif args.env == "coding":
            self.env = CodingSingleTurnEnv()
        elif args.env == "agentic_coding":
            self.env = CodingMultiTurnEnv(max_turns=args.max_turns)
        elif args.env == "native_coding":
            self.env = NativeToolCodingEnv(max_turns=args.max_turns)
        elif args.env == "swe_agent":
            self.env = MultiFileSWEEnv(max_turns=args.max_turns)
        elif args.env == "real_swe":
            self.env = RealRepoSWEEnv(max_turns=getattr(args, "real_swe_max_turns", args.max_turns))
        elif args.env == "ifeval":
            self.env = IFEvalEnv()
        elif args.env == "long_context":
            self.env = LongContextEnv()
        elif args.env == "fast_quant":
            self.env = FastQuantEnv()
        elif args.env == "pi_terminal":
            self.env = PiTerminalEnv(
                real_swe_max_turns=getattr(args, "real_swe_max_turns", args.max_turns),
                terminal_max_turns=min(args.max_turns, 10),
            )
        elif args.env == "research_data":
            self.env = ResearchDataEnv(max_turns=args.max_turns)
        elif args.env == "unified":
            self.env = UnifiedMultiDomainEnv(
                code_agentic_max_turns=getattr(args, "code_agentic_max_turns", min(args.max_turns, 6)),
                swe_max_turns=min(args.max_turns, 8),
                real_swe_max_turns=getattr(args, "real_swe_max_turns", max(args.max_turns, 12)),
                pi_max_turns=getattr(args, "real_swe_max_turns", 14),
                research_max_turns=min(args.max_turns, 10),
            )
        else:
            self.env = MathSingleTurnEnv(max_tokens=args.max_tokens)

        if self.is_coding_env:
            tasks = load_code_tasks(
                Path(args.train_dir),
                args.train_datasets,
            )
        elif args.env == "swe_agent":
            swe_file = Path(args.train_dir) / f"{args.train_datasets[0]}.jsonl"
            if not swe_file.exists():
                swe_file = Path(args.train_datasets[0])
            tasks = load_swe_tasks(swe_file)
        elif args.env == "real_swe":
            rs_file = Path(getattr(args, "real_swe_train_path", "") or args.train_datasets[0])
            tasks = load_real_swe_tasks(rs_file)
        elif args.env == "ifeval":
            if_file = Path(args.train_dir) / f"{args.train_datasets[0]}.jsonl"
            if not if_file.exists():
                if_file = Path(args.train_datasets[0])
            tasks = load_ifeval_tasks(if_file)
        elif args.env == "long_context":
            lc_file = Path(getattr(args, "long_context_train_path", "") or args.train_datasets[0])
            tasks = load_long_context_tasks(lc_file)
        elif args.env == "fast_quant":
            fq_file = Path(getattr(args, "fast_quant_train_path", "") or args.train_datasets[0])
            tasks = load_fast_quant_tasks(fq_file)
        elif args.env == "pi_terminal":
            pi_file = Path(getattr(args, "pi_terminal_train_path", "") or args.train_datasets[0])
            tasks = load_pi_terminal_tasks(pi_file)
        elif args.env == "research_data":
            rd_file = Path(getattr(args, "research_data_train_path", "") or args.train_datasets[0])
            tasks = load_research_data_tasks(rd_file)
        elif args.env == "unified":
            tasks = load_unified_tasks(
                math_dir=Path(args.train_dir) if args.train_datasets else None,
                math_datasets=args.train_datasets or None,
                min_math_difficulty=args.min_difficulty,
                code_dir=Path(args.code_dir) if getattr(args, "code_dir", None) else None,
                code_single_datasets=getattr(args, "code_single_datasets", None) or None,
                code_agentic_datasets=getattr(args, "code_agentic_datasets", None) or None,
                bcb_agentic_path=Path(getattr(args, "bcb_agentic_train_path", "")) if getattr(args, "bcb_agentic_train_path", None) else None,
                swe_path=Path(getattr(args, "swe_train_path", "")) if getattr(args, "swe_train_path", None) else None,
                real_swe_path=Path(getattr(args, "real_swe_train_path", "")) if getattr(args, "real_swe_train_path", None) else None,
                ifeval_path=Path(getattr(args, "ifeval_train_path", "")) if getattr(args, "ifeval_train_path", None) else None,
                long_context_path=Path(getattr(args, "long_context_train_path", "")) if getattr(args, "long_context_train_path", None) else None,
                fast_quant_path=Path(getattr(args, "fast_quant_train_path", "")) if getattr(args, "fast_quant_train_path", None) else None,
                pi_terminal_path=Path(getattr(args, "pi_terminal_train_path", "")) if getattr(args, "pi_terminal_train_path", None) else None,
                research_data_path=Path(getattr(args, "research_data_train_path", "")) if getattr(args, "research_data_train_path", None) else None,
            )
        else:
            tasks = load_math_tasks(
                Path(args.train_dir),
                args.train_datasets,
                min_difficulty=args.min_difficulty,
                max_difficulty=args.max_difficulty,
            )

        raw_dw = getattr(args, "domain_weights", None)
        domain_weights = (
            (json.loads(raw_dw) if isinstance(raw_dw, str) else dict(raw_dw))
            if raw_dw
            else None
        )
        if args.env == "unified" and domain_weights:
            self.curriculum: Any = WeightedDomainCurriculum(
                tasks=tasks,
                domain_weights={str(k).lower(): float(v) for k, v in domain_weights.items()},
                enabled=args.online_curriculum,
                seed=args.seed,
                retire_easy_after=args.retire_easy_after,
                retire_hard_after=args.retire_hard_after,
            )
        else:
            self.curriculum = OnlineTaskCurriculum(
                tasks=tasks,
                enabled=args.online_curriculum,
                seed=args.seed,
                retire_easy_after=args.retire_easy_after,
                retire_hard_after=args.retire_hard_after,
            )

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
        self.best_eval_avg: float = -1.0
        self.best_eval_step: int = 0
        self.best_sampler_path: str | None = None
        self.best_state_path: str | None = None
        self.saved_best_sampler_paths: list[str] = []
        self.saved_best_state_paths: list[str] = []

        self.out_dir = Path(args.out_dir) / args.run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "train_metrics.jsonl"
        self.wandb_run = None

    async def _rollout_worker(self, worker_id: int) -> None:
        while not self.stop_event.is_set():
            snap = self.policy
            if snap is None:
                await asyncio.sleep(0.1)
                continue

            task = await self.curriculum.next_task()
            group_effort = sample_effort_level(
                self.effort_probs,
                self.args.effort,
                self._effort_rng,
                task=task,
            )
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
                    effort=group_effort,
                    max_turns=self.args.max_turns if self.is_multi_turn else 1,
                    topk_sample_logprobs=self.algo.topk_sample_logprobs,
                    max_total_tokens=getattr(self.args, "max_total_tokens", 24576),
                )
            except Exception as exc:
                print(f"[worker {worker_id}] sampling error on {task['task_id']}: {exc}")
                await asyncio.sleep(1.0)
                continue

            if self.stop_event.is_set():
                break

            self.total_groups_sampled += 1
            if trajs:
                raw_rewards = [t.reward for t in trajs]
                await self.curriculum.record_outcome(task, raw_rewards)
                grp_raw_r = sum(raw_rewards) / len(raw_rewards)
                self.recent_unfiltered_rewards.append(grp_raw_r)
                if len(self.recent_unfiltered_rewards) > 64:
                    self.recent_unfiltered_rewards = self.recent_unfiltered_rewards[-64:]

                # Effort-conditional length-efficiency bonus (when length_bonus_min_effort > 0, never compresses effort=0.0!)
                apply_length_efficiency_bonus(
                    trajs,
                    length_bonus=float(getattr(self.args, "length_bonus", 0.0) or 0.0),
                    min_effort=float(getattr(self.args, "length_bonus_min_effort", 0.0) or 0.0),
                    episode_effort=group_effort,
                    budget=int(getattr(self.args, "max_total_tokens", self.args.max_tokens)),
                )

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

    async def _eval_generic_env(
        self,
        sampler: tinker.SamplingClient,
        env: Any,
        tasks: list[dict[str, Any]],
        *,
        name: str,
        effort: float,
        max_tokens: int,
        max_turns: int,
        concurrency: int = 10,
    ) -> dict[str, Any]:
        sem = asyncio.Semaphore(concurrency)

        async def _one(idx: int, task: dict[str, Any]) -> tuple[bool, int, bool, int]:
            tid = str(task.get("task_id") or task.get("id") or f"{name}_{idx}")
            async with sem:
                traj = await run_episode(
                    sampler=sampler,
                    policy_version=0,
                    renderer=self.renderer,
                    env=env,
                    task=task,
                    task_id=tid,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    effort=effort,
                    max_turns=max_turns,
                    max_total_tokens=getattr(self.args, "max_total_tokens", 24576),
                )
            return bool(traj.is_correct), int(traj.total_sampled_tokens), bool(traj.truncated), int(traj.num_turns)

        res = await asyncio.gather(*[_one(i, t) for i, t in enumerate(tasks)])
        n = max(1, len(res))
        return {
            "benchmark": name,
            "num_problems": len(res),
            "mean_acc": sum(1 for ok, _, _, _ in res if ok) / n,
            "avg_tokens": sum(tok for _, tok, _, _ in res) / n,
            "truncated_rate": sum(1 for _, _, tr, _ in res if tr) / n,
            "avg_turns": sum(tn for _, _, _, tn in res) / n,
        }

    async def _run_eval(self, sampler: tinker.SamplingClient, step: int) -> list[dict[str, Any]]:
        eval_dir = Path(self.args.eval_dir)
        code_eval_dir = Path(getattr(self.args, "code_eval_dir", "/home/jimmy/Documents/Github/tinker-math-rl/data/code/test"))
        summaries: list[dict[str, Any]] = []

        if self.args.env in ("unified", "long_context", "fast_quant", "pi_terminal", "research_data"):
            for bench in self.args.eval_benchmarks:
                if bench == "swe_agent":
                    swe_p = Path(getattr(self.args, "swe_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/swe/test_swe.jsonl")
                    if swe_p.is_file():
                        swe_tasks = load_swe_tasks(swe_p)[: min(self.args.eval_limit, 25)]
                        s = await self._eval_generic_env(
                            sampler, MultiFileSWEEnv(max_turns=min(self.args.max_turns, 8)), swe_tasks,
                            name="swe_agent", effort=self.args.effort, max_tokens=2048,
                            max_turns=min(self.args.max_turns, 8), concurrency=min(self.args.eval_concurrency, 8),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] swe_agent: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, turns={s['avg_turns']:.2f}")
                elif bench == "real_swe":
                    rs_p = Path(getattr(self.args, "real_swe_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/swe/test_real_swe.jsonl")
                    if rs_p.is_file():
                        rs_turns = getattr(self.args, "real_swe_max_turns", 14)
                        rs_tasks = load_real_swe_tasks(rs_p)[: min(self.args.eval_limit, 24)]
                        s = await self._eval_generic_env(
                            sampler, RealRepoSWEEnv(max_turns=rs_turns), rs_tasks,
                            name="real_swe", effort=self.args.effort, max_tokens=2048,
                            max_turns=rs_turns, concurrency=min(self.args.eval_concurrency, 8),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] real_swe: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, turns={s['avg_turns']:.2f}")
                elif bench == "long_context":
                    lc_p = Path(getattr(self.args, "long_context_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/long_context/test_long_context.jsonl")
                    if lc_p.is_file():
                        lc_tasks = load_long_context_tasks(lc_p)[: min(self.args.eval_limit, 24)]
                        s = await self._eval_generic_env(
                            sampler, LongContextEnv(), lc_tasks,
                            name="long_context", effort=self.args.effort, max_tokens=2048,
                            max_turns=1, concurrency=min(self.args.eval_concurrency, 10),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] long_context: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}")
                elif bench == "fast_quant":
                    fq_p = Path(getattr(self.args, "fast_quant_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/fast_quant/test_fast_quant.jsonl")
                    if fq_p.is_file():
                        fq_tasks = load_fast_quant_tasks(fq_p)[: min(self.args.eval_limit, 36)]
                        s = await self._eval_generic_env(
                            sampler, FastQuantEnv(), fq_tasks,
                            name="fast_quant", effort=0.0, max_tokens=1024,
                            max_turns=1, concurrency=min(self.args.eval_concurrency, 12),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] fast_quant: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}")
                elif bench == "pi_terminal":
                    pi_p = Path(getattr(self.args, "pi_terminal_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/pi_agent/test_pi_terminal.jsonl")
                    if pi_p.is_file():
                        pi_turns = getattr(self.args, "real_swe_max_turns", 14)
                        pi_tasks = load_pi_terminal_tasks(pi_p)[: min(self.args.eval_limit, 32)]
                        s = await self._eval_generic_env(
                            sampler, PiTerminalEnv(real_swe_max_turns=pi_turns), pi_tasks,
                            name="pi_terminal", effort=self.args.effort, max_tokens=2048,
                            max_turns=pi_turns, concurrency=min(self.args.eval_concurrency, 8),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] pi_terminal: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, turns={s['avg_turns']:.2f}")
                elif bench == "research_data":
                    rd_p = Path(getattr(self.args, "research_data_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/research_data/test_research_data.jsonl")
                    if rd_p.is_file():
                        rd_turns = min(self.args.max_turns, 10)
                        rd_tasks = load_research_data_tasks(rd_p)[: min(self.args.eval_limit, 32)]
                        s = await self._eval_generic_env(
                            sampler, ResearchDataEnv(max_turns=rd_turns), rd_tasks,
                            name="research_data", effort=self.args.effort, max_tokens=2048,
                            max_turns=rd_turns, concurrency=min(self.args.eval_concurrency, 8),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] research_data: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, turns={s['avg_turns']:.2f}")
                elif bench == "ifeval":
                    if_p = Path(getattr(self.args, "ifeval_eval_path", None) or "/home/jimmy/Documents/Github/tinker-math-rl/data/ifeval/test_ifeval.jsonl")
                    if if_p.is_file():
                        if_tasks = load_ifeval_tasks(if_p)[: min(self.args.eval_limit, 30)]
                        s = await self._eval_generic_env(
                            sampler, IFEvalEnv(), if_tasks,
                            name="ifeval_eff0", effort=0.0, max_tokens=1024,
                            max_turns=1, concurrency=self.args.eval_concurrency,
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] ifeval_eff0: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}")
                elif bench in ("leetcode", "codeforces", "bigcodebench_hard", "humanevalplus"):
                    c_path = code_eval_dir / f"{bench}.json"
                    if not c_path.exists():
                        c_path = code_eval_dir.parent / f"test_{bench}.jsonl"
                    if c_path.is_file():
                        c_tasks = load_code_tasks(c_path.parent, [c_path.stem])[: min(self.args.eval_limit, 25)]
                        s = await self._eval_generic_env(
                            sampler, CodingSingleTurnEnv(), c_tasks,
                            name=bench, effort=self.args.effort, max_tokens=4096,
                            max_turns=1, concurrency=min(self.args.eval_concurrency, 10),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}")
                elif bench.endswith("_native"):
                    base_b = bench[: -len("_native")]
                    c_path = code_eval_dir / f"{base_b}.json"
                    if not c_path.exists():
                        c_path = code_eval_dir.parent / f"test_{base_b}.jsonl"
                    if c_path.is_file():
                        c_tasks = load_code_tasks(c_path.parent, [c_path.stem])[: min(self.args.eval_limit, 24)]
                        nt = getattr(self.args, "code_agentic_max_turns", 5)
                        s = await self._eval_generic_env(
                            sampler, NativeToolCodingEnv(max_turns=nt), c_tasks,
                            name=bench, effort=self.args.effort, max_tokens=4096,
                            max_turns=nt, concurrency=min(self.args.eval_concurrency, 8),
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, turns={s['avg_turns']:.2f}")
                else:
                    ds_path = eval_dir / f"{bench}.json"
                    if ds_path.is_file():
                        out_file = self.out_dir / f"eval_step{step}_{bench}.json"
                        s = await evaluate_benchmark(
                            sampler=sampler, renderer=self.renderer, dataset_path=ds_path,
                            limit=self.args.eval_limit, max_tokens=self.args.eval_max_tokens,
                            temperature=self.args.eval_temperature, num_samples=self.args.eval_num_samples,
                            effort=self.args.effort, concurrency=self.args.eval_concurrency,
                            out_path=out_file, env_mode="math", max_turns=1,
                        )
                        summaries.append(s)
                        print(f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, avg_tok={s['avg_tokens']:.0f}, trunc={s['truncated_rate']*100:.1f}%")
            return summaries

        for bench in self.args.eval_benchmarks:
            ds_path = eval_dir / f"{bench}.json"
            if not ds_path.exists():
                continue
            out_file = self.out_dir / f"eval_step{step}_{bench}.json"
            if self.is_coding_env:
                s = await evaluate_code_benchmark(
                    sampler=sampler,
                    renderer=self.renderer,
                    dataset_path=ds_path,
                    limit=self.args.eval_limit,
                    max_tokens=self.args.eval_max_tokens,
                    temperature=self.args.eval_temperature,
                    num_samples=self.args.eval_num_samples,
                    effort=self.args.effort,
                    concurrency=self.args.eval_concurrency,
                    out_path=out_file,
                    env_mode=self.args.env,
                    max_turns=self.args.max_turns,
                )
                summaries.append(s)
                extra = f", turns={s['avg_turns']:.2f}" if self.args.env == "agentic_coding" else ""
                print(
                    f"  [EVAL step={step}] {bench}: pass@1={s['pass_at_1']*100:.1f}%, "
                    f"avg_tok={s['avg_tokens']:.0f}, trunc={s['truncated_rate']*100:.1f}%, "
                    f"syntax_err={s['syntax_error_rate']*100:.1f}%, "
                    f"indent_err={s['indentation_error_rate']*100:.1f}%{extra}"
                )
            else:
                s = await evaluate_benchmark(
                    sampler=sampler,
                    renderer=self.renderer,
                    dataset_path=ds_path,
                    limit=self.args.eval_limit,
                    max_tokens=self.args.eval_max_tokens,
                    temperature=self.args.eval_temperature,
                    num_samples=self.args.eval_num_samples,
                    effort=self.args.effort,
                    concurrency=self.args.eval_concurrency,
                    out_path=out_file,
                    env_mode=self.args.env,
                    max_turns=self.args.max_turns,
                )
                summaries.append(s)
                extra = (
                    f", turns={s['avg_turns']:.2f}, py={s['tool_use_rate']*100:.0f}%"
                    if self.args.env == "agentic_python"
                    else ""
                )
                print(
                    f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, "
                    f"avg_tok={s['avg_tokens']:.0f}, trunc={s['truncated_rate']*100:.1f}%{extra}"
                )
        return summaries

    async def run(self) -> None:
        print(
            f"=== Starting Async Tinker RL (Phase 2) ===\n"
            f"  run_name={self.args.run_name}\n"
            f"  base_model={self.args.base_model}\n"
            f"  env={self.args.env} (max_turns={self.args.max_turns})\n"
            f"  algo={self.algo.name} (loss_fn={self.algo.loss_fn}, provenance={self.algo.needs_provenance})\n"
            f"  optimizer={self.args.optimizer}, lr={self.args.lr} ({self.args.lr_schedule}, warmup={self.args.warmup_steps}, clip={self.args.grad_clip_norm}), rank={self.args.rank}\n"
            f"  train_tasks={len(self.curriculum.tasks)} from {self.args.train_datasets} (min_diff={self.args.min_difficulty}, curriculum={self.args.online_curriculum})\n"
            f"  steps={self.args.steps}, groups/step={self.args.groups_per_step}, G={self.args.group_size}, max_tokens={self.args.max_tokens}, effort={self.args.effort}\n"
            f"  workers={self.args.num_workers}, max_staleness={self.args.max_staleness}, eval_every={self.args.eval_every}"
        )

        service = tinker.ServiceClient()
        rest_client = service.create_rest_client()
        custom_loss_handle: tinker.LossHandle | None = None
        if self.algo.is_custom_rsc:
            assert self.algo.rsc_spec is not None
            custom_loss_handle = await register_rsc_loss(service, self.algo.rsc_spec)
            print(f"  Registered custom RSC loss: {custom_loss_handle.name} (spec={self.algo.rsc_spec})")

        opt_cfg = tinker.DimuonOptimizerConfig() if self.args.optimizer == "dimuon" else None
        tc = await service.create_lora_training_client(
            base_model=self.args.base_model,
            rank=self.args.rank,
            seed=self.args.seed,
            optimizer=opt_cfg,
            user_metadata={
                "project": "tinker-math-rl",
                "run_name": self.args.run_name,
                "algo": self.algo.name,
                "env": self.args.env,
                "optimizer": self.args.optimizer,
            },
        )
        if self.args.resume_from:
            if self.args.resume_optimizer:
                await tc.load_state_with_optimizer(self.args.resume_from)
            else:
                await tc.load_state(self.args.resume_from)
            print(f"  Resumed weights from: {self.args.resume_from}")

        print(f"  Tinker Console URL: {tc.get_console_url()}", flush=True)

        if self.args.wandb_project:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=self.args.wandb_project,
                    name=self.args.run_name,
                    config={**vars(self.args), "tinker_console_url": tc.get_console_url()},
                    tags=[
                        self.algo.name,
                        self.args.env,
                        self.args.optimizer,
                        f"tok{self.args.max_tokens}",
                    ],
                    reinit="finish_previous",
                )
                print(f"  W&B Run URL: {self.wandb_run.url}", flush=True)
            except Exception as exc:
                print(f"  [WARN] W&B init failed, continuing without W&B: {exc}", flush=True)
                self.wandb_run = None

        print("  Publishing initial policy snapshot...", flush=True)
        await self._publish_policy(tc, version=0)
        print("  Initial policy snapshot ready; launching rollout workers.", flush=True)

        workers = [
            asyncio.create_task(self._rollout_worker(i))
            for i in range(self.args.num_workers)
        ]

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

                step_lr = compute_scheduled_lr(
                    step=step,
                    total_steps=self.args.steps,
                    base_lr=self.args.lr,
                    schedule=self.args.lr_schedule,
                    warmup_steps=self.args.warmup_steps,
                    min_lr_ratio=self.args.min_lr_ratio,
                )
                optim_params = build_optim_params(
                    optimizer_name=self.args.optimizer,
                    lr=step_lr,
                    grad_clip_norm=self.args.grad_clip_norm,
                    weight_decay=self.args.weight_decay,
                )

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
                mean_turns = sum(t.num_turns for t in all_trajs) / max(1, len(all_trajs))
                trunc_rate = sum(1 for t in all_trajs if t.truncated) / max(1, len(all_trajs))
                mean_lag = sum(lags) / max(1, len(lags))
                curr_stats = self.curriculum.summary()

                record: dict[str, Any] = {
                    "step": step,
                    "algo": self.algo.name,
                    "env": self.args.env,
                    "optimizer": self.args.optimizer,
                    "lr": step_lr,
                    "num_datums": len(datums),
                    "mean_reward": round(unfiltered_reward, 4),
                    "filtered_reward": round(filtered_reward, 4),
                    "mean_tokens": round(mean_tok, 1),
                    "mean_turns": round(mean_turns, 2),
                    "trunc_rate": round(trunc_rate, 4),
                    "mean_policy_lag": round(mean_lag, 2),
                    "queue_size": self.ready_queue.qsize(),
                    "groups_sampled": self.total_groups_sampled,
                    "groups_zero_var": self.total_groups_skipped_zero_var,
                    "groups_all_correct": self.total_all_correct,
                    "groups_all_wrong": self.total_all_wrong,
                    "groups_stale": self.total_groups_skipped_stale,
                    "curriculum": curr_stats,
                    "step_time_s": round(step_dt, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "tinker_metrics": {k: float(v) for k, v in (fb_out.metrics or {}).items()},
                }

                turn_str = f" turns={mean_turns:.2f}" if self.is_multi_turn else ""
                if self.is_coding_env:
                    syn_rate = sum(1 for t in all_trajs if t.info.get("syntax_error")) / max(1, len(all_trajs))
                    ind_rate = sum(1 for t in all_trajs if t.info.get("indentation_error")) / max(1, len(all_trajs))
                    record["syntax_error_rate"] = round(syn_rate, 4)
                    record["indentation_error_rate"] = round(ind_rate, 4)
                    turn_str += f" syn={syn_rate*100:.1f}% ind={ind_rate*100:.1f}%"
                print(
                    f"[step {step:03d}/{self.args.steps}] "
                    f"raw_r={unfiltered_reward:.3f} filt_r={filtered_reward:.3f} "
                    f"tok={mean_tok:.0f}{turn_str} trunc={trunc_rate*100:.1f}% "
                    f"lr={step_lr:.2e} lag={mean_lag:.1f} q={self.ready_queue.qsize()} "
                    f"ok/bad={self.total_all_correct}/{self.total_all_wrong} "
                    f"ret={curr_stats['retired_tasks']} dt={step_dt:.1f}s"
                )

                if (self.args.eval_every > 0 and step % self.args.eval_every == 0) or step == self.args.steps:
                    assert self.policy is not None
                    eval_summaries = await self._run_eval(self.policy.sampler, step)
                    record["eval"] = eval_summaries
                    if eval_summaries:
                        avg_eval = sum(e["mean_acc"] for e in eval_summaries) / len(eval_summaries)
                        record["eval_avg_acc"] = round(avg_eval, 4)
                        if avg_eval > self.best_eval_avg:
                            self.best_eval_avg = avg_eval
                            self.best_eval_step = step
                            best_name = f"{self.args.run_name}_best_s{step}"
                            saved_sampler = await tc.save_weights_for_sampler(best_name)
                            self.best_sampler_path = getattr(saved_sampler, "path", str(saved_sampler))
                            self.saved_best_sampler_paths.append(self.best_sampler_path)
                            saved_state = await tc.save_state(f"{best_name}_state")
                            self.best_state_path = getattr(saved_state, "path", str(saved_state))
                            self.saved_best_state_paths.append(self.best_state_path)
                            print(
                                f"  [NEW BEST step={step}] avg_acc={avg_eval*100:.1f}% "
                                f"-> saved sampler={self.best_sampler_path} state={self.best_state_path}"
                            )
                            pruned = await prune_old_best_checkpoints(
                                rest_client,
                                self.saved_best_sampler_paths,
                                keep_last_n=getattr(self.args, "keep_last_n_best", 1),
                            )
                            pruned += await prune_old_best_checkpoints(
                                rest_client,
                                self.saved_best_state_paths,
                                keep_last_n=getattr(self.args, "keep_last_n_best", 1),
                            )
                            for old_p in pruned:
                                print(f"  [PRUNED] deleted older best checkpoint: {old_p}")

                with open(self.metrics_path, "a") as f:
                    f.write(json.dumps(record) + "\n")

                if self.wandb_run is not None:
                    wb_payload: dict[str, Any] = {
                        "train/raw_reward": unfiltered_reward,
                        "train/filtered_reward": filtered_reward,
                        "train/lr": step_lr,
                        "train/mean_tokens": mean_tok,
                        "train/mean_turns": mean_turns,
                        "train/trunc_rate": trunc_rate,
                        "train/policy_lag": mean_lag,
                        "train/queue_size": self.ready_queue.qsize(),
                        "train/groups_sampled": self.total_groups_sampled,
                        "train/groups_all_correct": self.total_all_correct,
                        "train/groups_all_wrong": self.total_all_wrong,
                        "train/curriculum_retired": curr_stats["retired_tasks"],
                        "train/curriculum_priority_pool": curr_stats["priority_pool"],
                        "train/step_time_s": step_dt,
                    }
                    for k, v in (fb_out.metrics or {}).items():
                        wb_payload[f"tinker/{k}"] = float(v)
                    for e in record.get("eval", []):
                        b = e["benchmark"]
                        wb_payload[f"eval/{b}_acc"] = e["mean_acc"]
                        wb_payload[f"eval/{b}_tokens"] = e["avg_tokens"]
                        wb_payload[f"eval/{b}_trunc"] = e["truncated_rate"]
                        if "syntax_error_rate" in e:
                            wb_payload[f"eval/{b}_syntax_err"] = e["syntax_error_rate"]
                            wb_payload[f"eval/{b}_indent_err"] = e["indentation_error_rate"]
                    if "syntax_error_rate" in record:
                        wb_payload["train/syntax_error_rate"] = record["syntax_error_rate"]
                        wb_payload["train/indentation_error_rate"] = record["indentation_error_rate"]
                    if "eval_avg_acc" in record:
                        wb_payload["eval/avg_acc"] = record["eval_avg_acc"]
                    self.wandb_run.log(wb_payload, step=step)

            # Save final resumable state AND directly sampleable sampler weights
            final_state = await tc.save_state(f"{self.args.run_name}_final")
            final_sampler = await tc.save_weights_for_sampler(f"{self.args.run_name}_final_sampler")
            print(f"Saved final state:   {final_state}")
            print(f"Saved final sampler: {final_sampler}")
            with open(self.out_dir / "run_summary.json", "w") as f:
                json.dump(
                    {
                        "run_name": self.args.run_name,
                        "algo": self.algo.name,
                        "env": self.args.env,
                        "optimizer": self.args.optimizer,
                        "console_url": tc.get_console_url(),
                        "checkpoint": getattr(final_state, "path", str(final_state)),
                        "final_sampler_path": getattr(final_sampler, "path", str(final_sampler)),
                        "best_eval_avg": round(self.best_eval_avg, 4),
                        "best_eval_step": self.best_eval_step,
                        "best_sampler_path": self.best_sampler_path,
                        "best_state_path": self.best_state_path,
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Async Agentic RL Trainer on Tinker (Phase 2).")
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI args override YAML).")
    p.add_argument("--run-name", required=False, default="tinker_rl_run")
    p.add_argument("--base-model", default=DEFAULT_MODEL)
    p.add_argument("--resume-from", default=None, help="Optional tinker:// state path to resume weights from.")
    p.add_argument("--resume-optimizer", action="store_true", help="Also restore optimizer state when resuming.")
    p.add_argument("--algo", choices=list(ALL_ALGOS), default="stable_reinforce")
    p.add_argument("--tis-cap", type=float, default=2.0)
    p.add_argument("--topk-aux", type=int, default=4)
    p.add_argument(
        "--env",
        choices=[
            "math",
            "agentic_python",
            "coding",
            "agentic_coding",
            "native_coding",
            "swe_agent",
            "real_swe",
            "ifeval",
            "long_context",
            "fast_quant",
            "pi_terminal",
            "research_data",
            "unified",
        ],
        default="math",
    )
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--code-agentic-max-turns", type=int, default=6)
    p.add_argument("--real-swe-max-turns", type=int, default=14)
    p.add_argument("--max-total-tokens", type=int, default=24576, help="Total multi-turn context budget guard.")
    p.add_argument("--length-bonus", type=float, default=0.0, help="Optional mild efficiency bonus on correct rollouts (e.g. 0.05).")
    p.add_argument(
        "--length-bonus-min-effort",
        type=float,
        default=0.0,
        help="Minimum episode effort required to apply length_bonus (set 0.01 in Phase 5+ to protect effort=0.0).",
    )
    p.add_argument(
        "--effort-probs",
        default=None,
        help="Optional JSON/YAML dict mapping Strata effort levels to sampling probabilities, e.g. '{\"0.0\": 0.15, \"0.2\": 0.55, \"0.7\": 0.30}'.",
    )
    p.add_argument(
        "--keep-last-n-best",
        type=int,
        default=1,
        help="Auto-prune older intermediate best_s* sampler checkpoints via Tinker RestClient, keeping last N.",
    )
    p.add_argument("--bcb-agentic-train-path", default=None, help="Dedicated BigCodeBench agentic JSONL path for unified env.")
    p.add_argument("--swe-train-path", default=None, help="Optional SWE JSONL path for unified env.")
    p.add_argument("--real-swe-train-path", default=None, help="Optional Real-World OSS SWE JSONL path for unified env.")
    p.add_argument("--ifeval-train-path", default=None, help="Optional IFEval JSONL path for unified env.")
    p.add_argument("--long-context-train-path", default=None, help="Optional Long-Context JSONL path.")
    p.add_argument("--fast-quant-train-path", default=None, help="Optional Fast-Quant JSONL path.")
    p.add_argument("--pi-terminal-train-path", default=None, help="Optional Pi Terminal Agent JSONL path.")
    p.add_argument("--research-data-train-path", default=None, help="Optional Research & Data-Analysis JSONL path.")
    p.add_argument("--code-dir", default=None, help="Optional code train dir for unified env.")
    p.add_argument("--code-single-datasets", nargs="*", default=None, help="Code single-turn datasets for unified env.")
    p.add_argument("--code-agentic-datasets", nargs="*", default=None, help="Code agentic datasets for unified env.")
    p.add_argument(
        "--domain-weights",
        default=None,
        help="Optional JSON/YAML dict mapping unified domains to sampling weights.",
    )
    p.add_argument("--swe-eval-path", default=None, help="Optional held-out SWE JSONL path for unified periodic eval.")
    p.add_argument("--real-swe-eval-path", default=None, help="Optional held-out Real-World OSS SWE JSONL path for unified periodic eval.")
    p.add_argument("--ifeval-eval-path", default=None, help="Optional held-out IFEval JSONL path for unified periodic eval.")
    p.add_argument("--long-context-eval-path", default=None, help="Optional held-out Long-Context JSONL path.")
    p.add_argument("--fast-quant-eval-path", default=None, help="Optional held-out Fast-Quant JSONL path.")
    p.add_argument("--pi-terminal-eval-path", default=None, help="Optional held-out Pi Terminal JSONL path.")
    p.add_argument("--research-data-eval-path", default=None, help="Optional held-out Research-Data JSONL path.")
    p.add_argument("--code-eval-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/code/test")

    # Data & curriculum
    p.add_argument("--train-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/train")
    p.add_argument("--train-datasets", nargs="+", default=["deepscaler", "aime"])
    p.add_argument("--min-difficulty", type=float, default=4.0)
    p.add_argument("--max-difficulty", type=float, default=None)
    p.add_argument("--online-curriculum", action="store_true", default=False)
    p.add_argument("--retire-easy-after", type=int, default=1)
    p.add_argument("--retire-hard-after", type=int, default=2)

    # Eval
    p.add_argument("--eval-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/test")
    p.add_argument("--eval-benchmarks", nargs="+", default=["amc23", "aime24", "aime25", "aime26"])
    p.add_argument("--eval-limit", type=int, default=30)
    p.add_argument("--eval-max-tokens", type=int, default=8192)
    p.add_argument("--eval-temperature", type=float, default=0.0)
    p.add_argument("--eval-num-samples", type=int, default=1)
    p.add_argument("--eval-concurrency", type=int, default=15)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results/runs")

    # Optimization & RL hyperparameters
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--groups-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--effort", type=float, default=0.25)
    p.add_argument("--optimizer", choices=["adam", "dimuon"], default="adam")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--warmup-steps", type=int, default=8)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--kl-coeff", type=float, default=None)
    p.add_argument("--no-std-norm", action="store_true")

    # Async pipeline knobs
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--sync-every", type=int, default=1)
    p.add_argument("--max-staleness", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="tinker-math-rl")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return apply_yaml_defaults(build_parser(), argv)


if __name__ == "__main__":
    asyncio.run(AsyncTinkerRLTrainer(parse_args()).run())
