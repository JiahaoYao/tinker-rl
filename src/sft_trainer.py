"""Stage 1 Distillation & KL-Anchored SFT / RFT Trainer on Tinker.

Features:
  - YAML experiment configs (`--config configs/sft_*.yaml`) via `config.apply_yaml_defaults`
    with full CLI override support
  - Streaming HuggingFace / Jackrong distillation & local RFT (`local:/path/to/rft.jsonl`)
    dataset loader (`sft_data.py`) with:
      * Exact Inkling2 effort-level conditioning (`Thinking effort level: {effort:g}`)
      * Eval-aligned boxed-answer instruction & answer normalization
      * Thinking trace length & quality filtering
  - Optional Base-Policy KL Anchor (`--kl-anchor-beta > 0`):
      * Precomputes step-0 base-model reference logprobs via `tc.forward(..., "cross_entropy")`
      * Trains with a `torch.fx`-traceable `forward_backward_custom` trust-region loss:
        `L = NLL + beta * mean_asst(0.5 * (log p_theta - log p_base)^2)`
        (strictly convex, zero exp-overflow risk, equals 2nd-order Taylor expansion of Forward/Reverse KL)
  - Periodic held-out math benchmark evaluation (`amc23`, `aime24`, `aime25`, `aime26`)
    with automatic best checkpoint saving (BOTH sampler weights AND resumable training state
    for Stage 2 RL `--resume-from <best_sft_checkpoint>`)
  - Dashboard-compatible JSONL metrics (`results/runs/<run_name>/train_metrics.jsonl`) and
    native W&B logging
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tinker
import torch
from tml_renderers.renderers import Inkling2

from async_trainer import build_optim_params, compute_scheduled_lr
from config import apply_yaml_defaults
from eval_math import DEFAULT_MODEL, evaluate_benchmark
from sft_data import PreparedSFTExample, load_sft_datums, resolve_dataset_specs

KL_SFT_INPUT_RANKS: dict[str, int] = {
    "logprobs": 1,
    "weights": 1,
    "base_logprobs": 1,
}


def make_kl_sft_loss_fn(kl_anchor_beta: float) -> Callable:
    """Build a pure `torch.fx`-traceable PerDatumLossFn for KL-anchored SFT.

    Loss per datum:
        L = NLL + beta * mean_asst(0.5 * (log p_theta - log p_base)^2)

    The L2 logprob trust-region anchor `0.5 * (lp - base_lp)^2` is strictly convex,
    never overflows, vanishes identically with zero gradient when `lp == base_lp`,
    and equals the 2nd-order Taylor expansion of both Forward and Reverse KL.
    """
    beta = float(kl_anchor_beta)

    def _kl_anchored_sft_loss(
        logprobs: torch.Tensor,
        weights: torch.Tensor,
        base_logprobs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        denom = torch.clamp(weights.sum(), min=1.0)
        nll = -(weights * logprobs).sum() / denom
        diff = logprobs - base_logprobs
        kl_anchor = (weights * 0.5 * diff * diff).sum() / denom
        kl_penalty = beta * kl_anchor
        total_loss = nll + kl_penalty
        metrics = {
            "custom/total_loss:mean": total_loss,
            "custom/nll:mean": nll,
            "custom/kl_anchor:mean": kl_anchor,
            "custom/kl_penalty:mean": kl_penalty,
        }
        return total_loss, metrics

    _kl_anchored_sft_loss.__name__ = "kl_anchored_sft_loss"
    return _kl_anchored_sft_loss


async def register_kl_sft_loss(
    service: tinker.ServiceClient,
    kl_anchor_beta: float,
) -> tinker.LossHandle:
    """Compile, validate, and register the KL-anchored SFT custom loss with Tinker."""
    fn = make_kl_sft_loss_fn(kl_anchor_beta)
    return await service.create_custom_loss(fn, input_ranks=KL_SFT_INPUT_RANKS)


def attach_base_logprobs(datum: tinker.Datum, base_logprobs: np.ndarray) -> tinker.Datum:
    """Return a copy of `datum` augmented with float32 `base_logprobs` for KL-anchored SFT."""
    weights_arr = datum.loss_fn_inputs["weights"].to_numpy()
    lp = np.asarray(base_logprobs, dtype=np.float32)
    if lp.shape != weights_arr.shape:
        raise ValueError(
            f"base_logprobs shape mismatch: got {lp.shape}, expected {weights_arr.shape}"
        )
    # Guard against any non-finite value on zero-weight prompt positions (0.0 * NaN = NaN)
    lp = np.where(np.isfinite(lp), lp, 0.0).astype(np.float32, copy=False)
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={
            "target_tokens": datum.loss_fn_inputs["target_tokens"],
            "weights": datum.loss_fn_inputs["weights"],
            "base_logprobs": lp,
        },
    )


def extract_sft_loss_and_nll(
    fb_out: tinker.ForwardBackwardOutput,
    datums: list[tinker.Datum],
) -> tuple[float, float]:
    """Extract `(loss, nll)` from a Tinker `cross_entropy` or KL-SFT `ForwardBackwardOutput`.

    Computes exact assistant-token-weighted NLL from per-datum `logprobs` returned by
    Tinker whenever available, with robust fallback to `fb_out.metrics`.
    """
    metrics = {k: float(v) for k, v in (fb_out.metrics or {}).items()}
    total_weight = 0.0
    for d in datums:
        w = d.loss_fn_inputs.get("weights")
        if w is not None:
            total_weight += float(np.sum(w.to_numpy()))

    # 1. Exact weighted NLL from per-datum logprobs (most accurate & invariant to reduction mode)
    exact_nll: float | None = None
    outputs = getattr(fb_out, "loss_fn_outputs", None) or []
    if len(outputs) == len(datums) and total_weight > 0.0:
        weighted_neg_lp = 0.0
        matched = 0
        for out, d in zip(outputs, datums, strict=True):
            if not isinstance(out, dict) or "logprobs" not in out:
                continue
            lp_tensor = out["logprobs"]
            lp_arr = lp_tensor.to_numpy() if hasattr(lp_tensor, "to_numpy") else np.asarray(lp_tensor, dtype=np.float32)
            w_arr = d.loss_fn_inputs["weights"].to_numpy()
            if lp_arr.shape == w_arr.shape:
                weighted_neg_lp += float(-np.sum(lp_arr * w_arr))
                matched += 1
        if matched == len(datums):
            exact_nll = weighted_neg_lp / max(total_weight, 1e-8)

    if exact_nll is None and "custom/nll:mean" in metrics and math.isfinite(metrics["custom/nll:mean"]):
        exact_nll = metrics["custom/nll:mean"]

    # 2. Extract Tinker-reported scalar loss metric (if present)
    metric_loss: float | None = None
    for key in ("custom/total_loss:mean", "loss:mean", "nll:mean", "cross_entropy:mean", "loss"):
        if key in metrics and math.isfinite(metrics[key]):
            metric_loss = metrics[key]
            break
    if metric_loss is None and "loss:sum" in metrics and math.isfinite(metrics["loss:sum"]):
        metric_loss = (
            metrics["loss:sum"] / max(total_weight, 1e-8)
            if total_weight > 0.0
            else metrics["loss:sum"]
        )

    if exact_nll is not None and math.isfinite(exact_nll):
        loss_val = metric_loss if (metric_loss is not None and math.isfinite(metric_loss)) else exact_nll
        return float(loss_val), float(exact_nll)

    if metric_loss is not None and math.isfinite(metric_loss):
        return float(metric_loss), float(metric_loss)

    return float("nan"), float("nan")


class DistillationSFTTrainer:
    """Stage 1 Distillation & KL-Anchored SFT Trainer built on Tinker."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.renderer = Inkling2()

        self.out_dir = Path(args.out_dir) / args.run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "train_metrics.jsonl"

        self.best_eval_avg: float = -1.0
        self.best_eval_step: int = 0
        self.best_sampler_path: str | None = None
        self.best_state_path: str | None = None
        self.wandb_run = None

    async def _run_eval(
        self,
        tc: tinker.TrainingClient,
        step: int,
    ) -> list[dict[str, Any]]:
        sampler = await tc.save_weights_and_get_sampling_client()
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
                temperature=self.args.eval_temperature,
                num_samples=self.args.eval_num_samples,
                effort=self.args.effort,
                concurrency=self.args.eval_concurrency,
                out_path=out_file,
                env_mode="math",
            )
            summaries.append(s)
            print(
                f"  [EVAL step={step}] {bench}: acc={s['mean_acc']*100:.1f}%, "
                f"avg_tok={s['avg_tokens']:.0f}, trunc={s['truncated_rate']*100:.1f}%"
            )
        return summaries

    def _prepare_dataset(self) -> tuple[list[PreparedSFTExample], dict[str, Any]]:
        specs = resolve_dataset_specs(
            datasets=self.args.datasets,
            dataset=self.args.dataset,
            dataset_config=self.args.dataset_config,
            split=self.args.split,
            domain_filter=self.args.domain_filter,
        )
        print("  Loading SFT dataset stream:")
        for sp in specs:
            print(
                f"    - repo={sp.repo} config={sp.config} split={sp.split} "
                f"weight={sp.weight} domains={sp.domain_filter}"
            )
        t0 = time.perf_counter()
        examples, stats = load_sft_datums(
            specs=specs,
            renderer=self.renderer,
            max_examples=self.args.max_examples,
            max_seq_tokens=self.args.max_seq_tokens,
            require_thinking=not self.args.allow_no_thinking,
            require_answer=True,
            min_thinking_chars=self.args.min_thinking_chars,
            max_thinking_chars=self.args.max_thinking_chars,
            effort=self.args.effort,
            normalize_boxed=self.args.normalize_boxed,
            require_boxed=self.args.require_boxed,
            append_boxed_instruction=self.args.append_boxed_instruction,
            truncate=self.args.truncate,
            seed=self.args.seed,
            shuffle=True,
            shuffle_buffer=self.args.shuffle_buffer,
            max_scan_per_source=self.args.max_scan,
            system_prompt=self.args.system_prompt,
        )
        load_dt = time.perf_counter() - t0
        if not examples:
            raise RuntimeError(
                f"No valid SFT examples loaded after scanning {stats.scanned} rows: {stats.to_dict()}"
            )
        avg_tot = sum(e.total_tokens for e in examples) / len(examples)
        avg_asst = sum(e.assistant_tokens for e in examples) / len(examples)
        stats_dict = {
            **stats.to_dict(),
            "load_time_s": round(load_dt, 2),
            "avg_total_tokens": round(avg_tot, 1),
            "avg_assistant_tokens": round(avg_asst, 1),
        }
        print(
            f"  Loaded {len(examples)} SFT datums (scanned={stats.scanned}, "
            f"too_long={stats.skipped_too_long}, empty_think={stats.skipped_empty_thinking}, "
            f"long_think={stats.skipped_thinking_too_long}, no_boxed={stats.skipped_no_boxed}, "
            f"avg_tok={avg_tot:.0f}, avg_asst_tok={avg_asst:.0f}) in {load_dt:.1f}s"
        )
        return examples, stats_dict

    async def _compute_base_logprobs(
        self,
        tc: tinker.TrainingClient,
        examples: list[PreparedSFTExample],
        unique_indices: list[int],
    ) -> dict[int, tinker.Datum]:
        """Compute step-0 base-model reference logprobs for every scheduled datum via `tc.forward`."""
        t0 = time.perf_counter()
        chunk_size = max(1, int(self.args.kl_ref_batch_size))
        anchored: dict[int, tinker.Datum] = {}
        print(
            f"  Precomputing step-0 base-policy reference logprobs for {len(unique_indices)} "
            f"unique datums (chunk_size={chunk_size})..."
        )
        for start in range(0, len(unique_indices), chunk_size):
            chunk_idxs = unique_indices[start : start + chunk_size]
            chunk_datums = [examples[i].datum for i in chunk_idxs]
            fwd_out = await tc.forward(chunk_datums, "cross_entropy")
            outputs = getattr(fwd_out, "loss_fn_outputs", None) or []
            if len(outputs) != len(chunk_datums):
                raise RuntimeError(
                    f"Expected {len(chunk_datums)} forward logprob outputs, got {len(outputs)}"
                )
            for idx, orig_datum, out in zip(chunk_idxs, chunk_datums, outputs, strict=True):
                if not isinstance(out, dict) or "logprobs" not in out:
                    raise RuntimeError(
                        f"Forward output missing 'logprobs' for datum idx={idx}: keys={list(out.keys()) if isinstance(out, dict) else type(out)}"
                    )
                lp_tensor = out["logprobs"]
                lp_arr = (
                    lp_tensor.to_numpy()
                    if hasattr(lp_tensor, "to_numpy")
                    else np.asarray(lp_tensor, dtype=np.float32)
                )
                anchored[idx] = attach_base_logprobs(orig_datum, lp_arr)
        dt = time.perf_counter() - t0
        print(f"  Precomputed base reference logprobs for {len(anchored)} datums in {dt:.1f}s")
        return anchored

    async def run(self) -> dict[str, Any]:
        print(
            f"=== Starting Stage 1 Distillation SFT on Tinker ===\n"
            f"  run_name={self.args.run_name}\n"
            f"  base_model={self.args.base_model}\n"
            f"  optimizer={self.args.optimizer}, lr={self.args.lr} "
            f"({self.args.lr_schedule}, warmup={self.args.warmup_steps}, clip={self.args.grad_clip_norm}), "
            f"rank={self.args.rank}, kl_anchor_beta={self.args.kl_anchor_beta}\n"
            f"  effort={self.args.effort}, normalize_boxed={self.args.normalize_boxed}, "
            f"require_boxed={self.args.require_boxed}, append_boxed_instruction={self.args.append_boxed_instruction}\n"
            f"  steps={self.args.steps}, batch_size={self.args.batch_size}, "
            f"max_seq_tokens={self.args.max_seq_tokens}, max_examples={self.args.max_examples}\n"
            f"  eval_every={self.args.eval_every}, eval_benchmarks={self.args.eval_benchmarks}, "
            f"eval_max_tokens={self.args.eval_max_tokens}"
        )

        examples, dataset_stats = self._prepare_dataset()

        service = tinker.ServiceClient()
        kl_loss_handle: tinker.LossHandle | None = None
        if self.args.kl_anchor_beta > 0.0:
            kl_loss_handle = await register_kl_sft_loss(service, self.args.kl_anchor_beta)
            print(
                f"  Registered KL-anchored SFT custom loss: {kl_loss_handle.name} "
                f"(kl_anchor_beta={self.args.kl_anchor_beta})"
            )

        opt_cfg = tinker.DimuonOptimizerConfig() if self.args.optimizer == "dimuon" else None
        tc = await service.create_lora_training_client(
            base_model=self.args.base_model,
            rank=self.args.rank,
            seed=self.args.seed,
            optimizer=opt_cfg,
            user_metadata={
                "project": "tinker-math-rl",
                "run_name": self.args.run_name,
                "algo": "kl_sft" if kl_loss_handle is not None else "sft",
                "stage": "distill_sft",
                "optimizer": self.args.optimizer,
            },
        )

        if self.args.resume_from:
            if self.args.resume_optimizer:
                await tc.load_state_with_optimizer(self.args.resume_from)
            else:
                await tc.load_state(self.args.resume_from)
            print(f"  Resumed weights from: {self.args.resume_from}")

        console_url = tc.get_console_url()
        print(f"  Tinker Console URL: {console_url}")

        # Pre-plan deterministic batch indices so KL reference logprobs are computed only for used datums
        rng = random.Random(self.args.seed)
        order = list(range(len(examples)))
        cursor = 0
        scheduled_batches: list[list[int]] = []
        for _ in range(self.args.steps):
            batch_idxs: list[int] = []
            while len(batch_idxs) < self.args.batch_size:
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_idxs.append(order[cursor])
                cursor += 1
            scheduled_batches.append(batch_idxs)

        anchored_datums: dict[int, tinker.Datum] = {}
        if kl_loss_handle is not None:
            unique_indices = sorted({i for b in scheduled_batches for i in b})
            anchored_datums = await self._compute_base_logprobs(tc, examples, unique_indices)

        if self.args.wandb_project:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=self.args.wandb_project,
                    name=self.args.run_name,
                    config={
                        **vars(self.args),
                        "algo": "kl_sft" if kl_loss_handle is not None else "sft",
                        "tinker_console_url": console_url,
                        "dataset_stats": dataset_stats,
                    },
                    tags=[
                        "sft",
                        "kl_sft" if kl_loss_handle is not None else "distill",
                        self.args.optimizer,
                        f"seq{self.args.max_seq_tokens}",
                    ],
                    reinit="finish_previous",
                )
                print(f"  W&B Run URL: {self.wandb_run.url}")
            except Exception as exc:
                print(f"  [WARN] W&B init failed, continuing without W&B: {exc}")
                self.wandb_run = None

        t_start = time.perf_counter()
        last_loss = float("nan")
        last_nll = float("nan")
        last_kl_anchor = 0.0

        try:
            for step, batch_idxs in enumerate(scheduled_batches, start=1):
                step_t0 = time.perf_counter()
                batch_items = [examples[i] for i in batch_idxs]
                if kl_loss_handle is not None:
                    datums = [anchored_datums[i] for i in batch_idxs]
                else:
                    datums = [item.datum for item in batch_items]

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

                if kl_loss_handle is not None:
                    fb_future = tc.forward_backward_custom(datums, kl_loss_handle)
                else:
                    fb_future = tc.forward_backward(datums, "cross_entropy")
                opt_future = tc.optim_step(optim_params)
                fb_out = await fb_future
                await opt_future

                loss_val, nll_val = extract_sft_loss_and_nll(fb_out, datums)
                tinker_metrics = {k: float(v) for k, v in (fb_out.metrics or {}).items()}
                kl_anchor_val = float(tinker_metrics.get("custom/kl_anchor:mean", 0.0))
                kl_penalty_val = float(tinker_metrics.get("custom/kl_penalty:mean", 0.0))
                last_loss, last_nll, last_kl_anchor = loss_val, nll_val, kl_anchor_val
                step_dt = time.perf_counter() - step_t0

                mean_tok = sum(item.total_tokens for item in batch_items) / len(batch_items)
                mean_asst_tok = sum(item.assistant_tokens for item in batch_items) / len(batch_items)
                epoch_frac = (step * self.args.batch_size) / max(1, len(examples))

                record: dict[str, Any] = {
                    "step": step,
                    "algo": "kl_sft" if kl_loss_handle is not None else "sft",
                    "optimizer": self.args.optimizer,
                    "loss": round(loss_val, 5) if math.isfinite(loss_val) else None,
                    "nll": round(nll_val, 5) if math.isfinite(nll_val) else None,
                    "kl_anchor": round(kl_anchor_val, 6) if math.isfinite(kl_anchor_val) else None,
                    "kl_penalty": round(kl_penalty_val, 6) if math.isfinite(kl_penalty_val) else None,
                    "lr": step_lr,
                    "num_datums": len(datums),
                    "mean_tokens": round(mean_tok, 1),
                    "mean_assistant_tokens": round(mean_asst_tok, 1),
                    "epoch": round(epoch_frac, 3),
                    "step_time_s": round(step_dt, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "tinker_metrics": tinker_metrics,
                }

                kl_str = f" kl={kl_anchor_val:.4f}" if kl_loss_handle is not None else ""
                print(
                    f"[SFT step {step:03d}/{self.args.steps}] "
                    f"loss={loss_val:.4f} nll={nll_val:.4f}{kl_str} "
                    f"lr={step_lr:.2e} tok={mean_tok:.0f} (asst={mean_asst_tok:.0f}) "
                    f"ep={epoch_frac:.2f} dt={step_dt:.1f}s"
                )

                should_eval = self.args.eval_every > 0 and (
                    step % self.args.eval_every == 0 or step == self.args.steps
                )
                if should_eval:
                    eval_summaries = await self._run_eval(tc, step)
                    record["eval"] = eval_summaries
                    if eval_summaries:
                        avg_eval = sum(e["mean_acc"] for e in eval_summaries) / len(eval_summaries)
                        record["eval_avg_acc"] = round(avg_eval, 4)
                        if avg_eval > self.best_eval_avg:
                            self.best_eval_avg = avg_eval
                            self.best_eval_step = step
                            best_name = f"{self.args.run_name}_best_s{step}"
                            saved_sampler = await tc.save_weights_for_sampler(best_name)
                            saved_state = await tc.save_state(f"{best_name}_state")
                            self.best_sampler_path = getattr(
                                saved_sampler, "path", str(saved_sampler)
                            )
                            self.best_state_path = getattr(
                                saved_state, "path", str(saved_state)
                            )
                            print(
                                f"  [NEW BEST step={step}] avg_acc={avg_eval*100:.1f}% "
                                f"-> sampler={self.best_sampler_path} | state={self.best_state_path}"
                            )

                if self.args.save_every > 0 and step % self.args.save_every == 0 and step < self.args.steps:
                    ckpt = await tc.save_state(f"{self.args.run_name}_s{step}")
                    ckpt_path = getattr(ckpt, "path", str(ckpt))
                    record["checkpoint"] = ckpt_path
                    print(f"  [CKPT step={step}] saved state: {ckpt_path}")

                with open(self.metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                if self.wandb_run is not None:
                    wb_payload: dict[str, Any] = {
                        "train/loss": loss_val,
                        "train/nll": nll_val,
                        "train/lr": step_lr,
                        "train/mean_tokens": mean_tok,
                        "train/mean_assistant_tokens": mean_asst_tok,
                        "train/epoch": epoch_frac,
                        "train/step_time_s": step_dt,
                    }
                    if kl_loss_handle is not None:
                        wb_payload["train/kl_anchor"] = kl_anchor_val
                        wb_payload["train/kl_penalty"] = kl_penalty_val
                    for k, v in tinker_metrics.items():
                        wb_payload[f"tinker/{k}"] = float(v)
                    for e in record.get("eval", []):
                        b = e["benchmark"]
                        wb_payload[f"eval/{b}_acc"] = e["mean_acc"]
                        wb_payload[f"eval/{b}_tokens"] = e["avg_tokens"]
                        wb_payload[f"eval/{b}_trunc"] = e["truncated_rate"]
                    if "eval_avg_acc" in record:
                        wb_payload["eval/avg_acc"] = record["eval_avg_acc"]
                    self.wandb_run.log(wb_payload, step=step)

            # Save final resumable training state (for Stage 2 RL `--resume-from`) + sampler weights
            final_state = await tc.save_state(f"{self.args.run_name}_final")
            final_sampler = await tc.save_weights_for_sampler(
                f"{self.args.run_name}_final_sampler"
            )
            final_state_path = getattr(final_state, "path", str(final_state))
            final_sampler_path = getattr(final_sampler, "path", str(final_sampler))
            print(f"Saved final state:   {final_state_path}")
            print(f"Saved final sampler: {final_sampler_path}")

            summary = {
                "run_name": self.args.run_name,
                "algo": "kl_sft" if kl_loss_handle is not None else "sft",
                "optimizer": self.args.optimizer,
                "base_model": self.args.base_model,
                "console_url": console_url,
                "checkpoint": final_state_path,
                "final_sampler_path": final_sampler_path,
                "best_eval_avg": round(self.best_eval_avg, 4),
                "best_eval_step": self.best_eval_step,
                "best_sampler_path": self.best_sampler_path,
                "best_checkpoint": self.best_state_path,
                "final_loss": round(last_loss, 5) if math.isfinite(last_loss) else None,
                "final_nll": round(last_nll, 5) if math.isfinite(last_nll) else None,
                "final_kl_anchor": round(last_kl_anchor, 6) if math.isfinite(last_kl_anchor) else None,
                "dataset_stats": dataset_stats,
                "args": vars(self.args),
            }
            with open(self.out_dir / "run_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            return summary
        finally:
            if self.wandb_run is not None:
                self.wandb_run.finish()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 Distillation & KL-Anchored SFT Trainer on Tinker.")
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI args override YAML).")
    p.add_argument("--run-name", default="tinker_sft_run")
    p.add_argument("--base-model", default=DEFAULT_MODEL)
    p.add_argument("--resume-from", default=None, help="Optional tinker:// state path to resume from.")
    p.add_argument("--resume-optimizer", action="store_true", help="Also restore optimizer state when resuming.")

    # Dataset & formatting configuration
    p.add_argument(
        "--dataset",
        default="Jackrong/DeepSeek-V4-Pro-Distilled-200K",
        help="HF dataset repo, preset alias, or local:/path/to/file.jsonl (used when --datasets is not set).",
    )
    p.add_argument("--dataset-config", default=None, help="Optional HF dataset config name (e.g. Math).")
    p.add_argument("--split", default="train")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional list of dataset specs/presets/local:paths for multi-dataset mixtures.",
    )
    p.add_argument("--domain-filter", nargs="+", default=None, help="Optional allowed domain names.")
    p.add_argument("--max-examples", type=int, default=2000, help="Max curated examples (<=0 for unlimited).")
    p.add_argument("--max-seq-tokens", type=int, default=8192)
    p.add_argument("--max-scan", type=int, default=None, help="Optional max raw rows scanned per source.")
    p.add_argument("--shuffle-buffer", type=int, default=512)
    p.add_argument("--allow-no-thinking", action="store_true", default=False)
    p.add_argument("--min-thinking-chars", type=int, default=100, help="Min thinking trace chars when thinking is required.")
    p.add_argument("--max-thinking-chars", type=int, default=None, help="Optional max thinking trace chars.")
    p.add_argument(
        "--normalize-boxed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize unboxed math answers (e.g. \\(81\\), $81$) into \\boxed{...}.",
    )
    p.add_argument(
        "--require-boxed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip SFT examples whose final answer has no extractable \\boxed{...}.",
    )
    p.add_argument(
        "--append-boxed-instruction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append eval math instruction so SFT prompts match eval prompts 1:1.",
    )
    p.add_argument("--truncate", action="store_true", default=False)
    p.add_argument("--system-prompt", default=None)

    # Optimization & KL-anchor hyperparameters
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--optimizer", choices=["adam", "dimuon"], default="adam")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--warmup-steps", type=int, default=8)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--kl-anchor-beta",
        type=float,
        default=0.0,
        help="Base-policy L2 logprob trust-region anchor weight `0.5 * beta * (lp - base_lp)^2` (0 disables).",
    )
    p.add_argument(
        "--kl-ref-batch-size",
        type=int,
        default=16,
        help="Chunk size for step-0 base-policy reference forward passes when --kl-anchor-beta > 0.",
    )
    p.add_argument("--save-every", type=int, default=0)

    # Held-out math evaluation & Inkling2 effort conditioning
    p.add_argument("--eval-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/test")
    p.add_argument("--eval-benchmarks", nargs="+", default=["amc23", "aime24", "aime25", "aime26"])
    p.add_argument("--eval-limit", type=int, default=30)
    p.add_argument("--eval-max-tokens", type=int, default=8192)
    p.add_argument("--eval-temperature", type=float, default=0.0)
    p.add_argument("--eval-num-samples", type=int, default=1)
    p.add_argument("--eval-concurrency", type=int, default=15)
    p.add_argument("--eval-every", type=int, default=20, help="Evaluate every N steps (0 disables eval).")
    p.add_argument(
        "--effort",
        type=float,
        default=0.25,
        help="Inkling2 thinking effort level applied to BOTH SFT training prompts and math eval.",
    )

    # Output & tracking
    p.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results/runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="tinker-math-rl")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return apply_yaml_defaults(build_parser(), argv)


if __name__ == "__main__":
    asyncio.run(DistillationSFTTrainer(parse_args()).run())
