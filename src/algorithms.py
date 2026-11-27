"""RL algorithm adapters mapping Trajectories -> Tinker Datums & loss configs.

Supports two families seamlessly under one unified `AlgoConfig` interface:

1. Tinker Native RL Losses (`training_client.forward_backward`):
   - `grpo`             -> `importance_sampling`
   - `ppo`              -> `ppo`
   - `cispo`            -> `cispo`
   - `gspo`             -> `gspo` (requires `sequence_ratio_mask`)
   - `stable_reinforce` -> `stable_reinforce` (requires `record_stability_info=True` + provenance spans)

2. Custom Score Centering / RSC Losses (`training_client.forward_backward_custom`):
   - `sc`                      -> Pure Score Centering (no IS, no KL)
   - `sc_tis`                  -> Score Centering + TIS
   - `rsc`                     -> Regularized Score Centering (SC + Reverse KL(pi || mu))
   - `rsc_tis`                 -> Full RSC + TIS (SC + TIS + Reverse KL(pi || mu))
   - `custom_stable_reinforce` -> Custom StableReinforce (SC + TIS + Forward KL(mu || pi))
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import tinker

from env import Trajectory
from rsc_losses import PRESET_RSC_SPECS, RSCLossSpec

AlgoName = Literal[
    "grpo",
    "ppo",
    "cispo",
    "gspo",
    "stable_reinforce",
    "sc",
    "sc_tis",
    "rsc",
    "rsc_tis",
    "custom_stable_reinforce",
]

ALL_ALGOS: tuple[AlgoName, ...] = (
    "grpo",
    "ppo",
    "cispo",
    "gspo",
    "stable_reinforce",
    "sc",
    "sc_tis",
    "rsc",
    "rsc_tis",
    "custom_stable_reinforce",
)

ALGO_TO_LOSS_FN: dict[str, str] = {
    "grpo": "importance_sampling",
    "ppo": "ppo",
    "cispo": "cispo",
    "gspo": "gspo",
    "stable_reinforce": "stable_reinforce",
}


@dataclass(frozen=True)
class AlgoConfig:
    name: AlgoName
    normalize_std: bool = True
    kl_coeff: float | None = None
    tis_cap: float = 2.0
    topk_aux: int = 4

    @property
    def is_custom_rsc(self) -> bool:
        return self.name in PRESET_RSC_SPECS

    @property
    def loss_fn(self) -> str:
        if self.is_custom_rsc:
            return f"custom:{self.name}"
        return ALGO_TO_LOSS_FN[self.name]

    @property
    def needs_provenance(self) -> bool:
        return self.name == "stable_reinforce"

    @property
    def topk_sample_logprobs(self) -> int:
        return self.topk_aux if self.is_custom_rsc else 0

    @property
    def rsc_spec(self) -> RSCLossSpec | None:
        if not self.is_custom_rsc:
            return None
        base = PRESET_RSC_SPECS[self.name]
        overrides: dict[str, object] = {"tis_cap": self.tis_cap, "topk_aux": self.topk_aux}
        if self.kl_coeff is not None:
            overrides["kl_beta"] = float(self.kl_coeff)
        return replace(base, **overrides)

    @property
    def loss_fn_config(self) -> dict[str, float | str] | None:
        if self.name == "stable_reinforce" and self.kl_coeff is not None:
            return {"kl_coeff": float(self.kl_coeff)}
        return None


def compute_group_advantages(
    trajectories: list[Trajectory],
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> list[float] | None:
    """Compute group-relative advantages (GRPO / Dr.GRPO).

    Returns None if all trajectories in the group have identical reward (zero variance),
    signaling the caller to skip the group.
    """
    if len(trajectories) < 2:
        return None
    rewards = np.array([t.reward for t in trajectories], dtype=np.float32)
    std = float(rewards.std())
    if std < eps:
        return None
    mean = float(rewards.mean())
    if normalize_std:
        advs = (rewards - mean) / (std + eps)
    else:
        advs = rewards - mean
    return [float(a) for a in advs]


def _trajectory_to_rsc_datum(
    traj: Trajectory,
    advantage: float,
    topk_aux: int,
) -> tinker.Datum | None:
    """Build a 2D `target_tokens` Datum ([L, K+1]) for RSC / Score Centering custom losses."""
    all_tokens: list[int] = []
    all_mu_lps: list[float] = []
    all_advs: list[float] = []
    all_mask: list[float] = []
    all_aux_ids: list[list[int]] = []
    all_aux_lps: list[list[float]] = []

    zero_ids = [0] * topk_aux
    zero_lps = [0.0] * topk_aux

    for seg in traj.segments:
        n = len(seg.tokens)
        if n == 0:
            continue
        all_tokens.extend(seg.tokens)
        if seg.kind == "sampled":
            lps = seg.logprobs if seg.logprobs is not None else [0.0] * n
            if seg.aux_token_ids is None or seg.aux_logprobs is None:
                raise ValueError(
                    "RSC/SC custom losses require topk_sample_logprobs > 0 during sampling"
                )
            all_mu_lps.extend(lps)
            all_advs.extend([advantage] * n)
            all_mask.extend([1.0] * n)
            all_aux_ids.extend(seg.aux_token_ids)
            all_aux_lps.extend(seg.aux_logprobs)
        else:
            all_mu_lps.extend([0.0] * n)
            all_advs.extend([0.0] * n)
            all_mask.extend([0.0] * n)
            all_aux_ids.extend([zero_ids] * n)
            all_aux_lps.extend([zero_lps] * n)

    if len(all_tokens) < 2:
        return None

    input_tokens = all_tokens[:-1]
    L = len(input_tokens)
    mask_arr = np.array(all_mask[1:], dtype=np.float32)
    if float(mask_arr.sum()) <= 0.0:
        return None

    target_tokens = np.zeros((L, topk_aux + 1), dtype=np.int64)
    target_tokens[:, 0] = np.array(all_tokens[1:], dtype=np.int64)

    aux_ids_arr = np.array(all_aux_ids[1:], dtype=np.int64)
    aux_lps_arr = np.array(all_aux_lps[1:], dtype=np.float32)
    # Pad/slice gracefully in case server returns fewer than K tokens
    k_actual = min(topk_aux, aux_ids_arr.shape[1])
    target_tokens[:, 1 : 1 + k_actual] = aux_ids_arr[:, :k_actual]

    aux_mu_lps = np.zeros((L, topk_aux), dtype=np.float32)
    aux_mu_lps[:, :k_actual] = aux_lps_arr[:, :k_actual]

    # Normalized behavior weights w_{t,k} = mu(a_{t,k}) / sum_j mu(a_{t,j})
    shifted = aux_mu_lps - aux_mu_lps.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    if k_actual < topk_aux:
        probs[:, k_actual:] = 0.0
    aux_weights = (probs / np.clip(probs.sum(axis=-1, keepdims=True), 1e-8, None)).astype(
        np.float32
    )
    # Zero out aux_weights on prompt positions for cleanliness
    aux_weights *= mask_arr[:, None]

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "mu_logprobs": np.array(all_mu_lps[1:], dtype=np.float32),
            "aux_mu_logprobs": aux_mu_lps,
            "aux_weights": aux_weights,
            "advantages": np.array(all_advs[1:], dtype=np.float32),
            "mask": mask_arr,
        },
    )


def trajectory_to_datum(
    traj: Trajectory,
    advantage: float,
    algo: AlgoConfig,
) -> tinker.Datum | None:
    """Convert a single- or multi-turn Trajectory into a Tinker Datum for the target algorithm."""
    if algo.is_custom_rsc:
        return _trajectory_to_rsc_datum(traj, advantage, topk_aux=algo.topk_aux)

    all_tokens: list[int] = []
    all_logprobs: list[float] = []
    all_advs: list[float] = []
    all_mask: list[float] = []

    for seg in traj.segments:
        n = len(seg.tokens)
        if n == 0:
            continue
        all_tokens.extend(seg.tokens)
        if seg.kind == "sampled":
            lps = seg.logprobs if seg.logprobs is not None else [0.0] * n
            all_logprobs.extend(lps)
            all_advs.extend([advantage] * n)
            all_mask.extend([1.0] * n)
        else:
            all_logprobs.extend([0.0] * n)
            all_advs.extend([0.0] * n)
            all_mask.extend([0.0] * n)

    if len(all_tokens) < 2:
        return None

    # Next-token shift: model_input = tokens[:-1], targets/advantages/logprobs = tokens[1:]
    input_tokens = all_tokens[:-1]
    target_tokens = all_tokens[1:]
    target_logprobs = all_logprobs[1:]
    target_advs = all_advs[1:]
    target_mask = all_mask[1:]

    if sum(target_mask) <= 0.0:
        return None

    loss_fn_inputs: dict[str, object] = {
        "target_tokens": target_tokens,
        "advantages": target_advs,
        "logprobs": target_logprobs,
    }
    if algo.name == "gspo":
        loss_fn_inputs["sequence_ratio_mask"] = target_mask

    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs=loss_fn_inputs,
    )

    if algo.needs_provenance:
        mi_spans: list[tinker.PromptProvenanceSpan | tinker.SampledProvenanceSpan] = []
        lf_spans: list[tinker.PromptProvenanceSpan | tinker.SampledProvenanceSpan] = []

        total_len = len(all_tokens)
        cursor = 0
        for seg in traj.segments:
            n = len(seg.tokens)
            if n == 0:
                continue
            if not seg.sequence_id:
                raise ValueError(
                    "stable_reinforce requires sequence_id on all segments "
                    "(ensure save_weights_and_get_sampling_client(record_stability_info=True))"
                )
            seg_start = cursor
            seg_end = cursor + n

            mi_lo = max(seg_start, 0)
            mi_hi = min(seg_end, total_len - 1)
            if mi_hi > mi_lo:
                span_cls = (
                    tinker.SampledProvenanceSpan
                    if seg.kind == "sampled"
                    else tinker.PromptProvenanceSpan
                )
                mi_spans.append(
                    span_cls(
                        sequence_id=seg.sequence_id,
                        offset=seg.offset + (mi_lo - seg_start),
                        length=mi_hi - mi_lo,
                    )
                )

            lf_lo = max(seg_start, 1)
            lf_hi = min(seg_end, total_len)
            if lf_hi > lf_lo:
                span_cls = (
                    tinker.SampledProvenanceSpan
                    if seg.kind == "sampled"
                    else tinker.PromptProvenanceSpan
                )
                lf_spans.append(
                    span_cls(
                        sequence_id=seg.sequence_id,
                        offset=seg.offset + (lf_lo - seg_start),
                        length=lf_hi - lf_lo,
                    )
                )

            cursor = seg_end

        datum = datum.with_provenance(model_input=mi_spans, loss_fn_inputs=lf_spans)

    return datum
