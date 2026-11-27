"""Modular Score Centering & Regularized Score Centering (RSC) custom losses for Tinker.

Implements the family of off-policy / asynchronous RL losses from:
  - "Score Centering Stabilizes Off-policy Reinforcement Learning" (arXiv:2609.20807)
  - "Regularized Score Centering" (arXiv:2611.21791)
  - Custom StableReinforce-style variant (Score Centering + TIS + Forward KL)

Every loss is `torch.fx`-traceable so it can be registered via
`service.create_custom_loss(fn, input_ranks=...)` and executed via
`training_client.forward_backward_custom(datums, loss_handle)`.

Tensor layout for each Datum (length L = len(full_tokens) - 1, K = topk_sample_logprobs):
  - `target_tokens`   : int64  [L, K + 1]  col 0 = actual next token, cols 1..K = aux tokens from mu
  - `logprobs` (arg)  : float32[L, K + 1]  learner log pi_theta(token | h_t) for those K+1 tokens
  - `mu_logprobs`     : float32[L]         behavior log mu(a_t | h_t) for col 0
  - `aux_mu_logprobs` : float32[L, K]      behavior log mu(a_{t,k} | h_t) for cols 1..K
  - `aux_weights`     : float32[L, K]      normalized behavior weights w_{t,k} summing to 1 over K
  - `advantages`      : float32[L]         group-relative advantage A_t (0 on prompt tokens)
  - `mask`            : float32[L]         1.0 on sampled assistant tokens, 0.0 on prompt/obs tokens
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch
import tinker

KLMode = Literal["none", "reverse", "forward"]

RSC_INPUT_RANKS: dict[str, int] = {
    "logprobs": 2,
    "mu_logprobs": 1,
    "aux_mu_logprobs": 2,
    "aux_weights": 2,
    "advantages": 1,
    "mask": 1,
}


@dataclass(frozen=True)
class RSCLossSpec:
    """Composable specification for Score Centering / RSC / Custom StableReinforce losses."""

    name: str
    use_score_centering: bool = True
    use_tis: bool = True
    tis_cap: float = 2.0
    kl_mode: KLMode = "reverse"  # "none" | "reverse" (KL(pi||mu)) | "forward" (KL(mu||pi))
    kl_beta: float = 0.05
    aux_rho_cap: float = 10.0
    topk_aux: int = 4


PRESET_RSC_SPECS: dict[str, RSCLossSpec] = {
    # Exp 1: Pure Score Centering (no IS, no KL)
    "sc": RSCLossSpec(
        name="sc",
        use_score_centering=True,
        use_tis=False,
        kl_mode="none",
        kl_beta=0.0,
    ),
    # Exp 2: Score Centering + Truncated Importance Sampling
    "sc_tis": RSCLossSpec(
        name="sc_tis",
        use_score_centering=True,
        use_tis=True,
        tis_cap=2.0,
        kl_mode="none",
        kl_beta=0.0,
    ),
    # Exp 3: Regularized Score Centering (RSC) without IS (SC + Reverse KL)
    "rsc": RSCLossSpec(
        name="rsc",
        use_score_centering=True,
        use_tis=False,
        kl_mode="reverse",
        kl_beta=0.05,
    ),
    # Exp 4: RSC + TIS (full paper algorithm: SC + TIS + Reverse KL(pi || mu))
    "rsc_tis": RSCLossSpec(
        name="rsc_tis",
        use_score_centering=True,
        use_tis=True,
        tis_cap=2.0,
        kl_mode="reverse",
        kl_beta=0.05,
    ),
    # Exp 5: Custom StableReinforce (SC + TIS + Forward KL(mu || pi))
    "custom_stable_reinforce": RSCLossSpec(
        name="custom_stable_reinforce",
        use_score_centering=True,
        use_tis=True,
        tis_cap=2.0,
        kl_mode="forward",
        kl_beta=0.05,
    ),
}


def make_rsc_loss_fn(spec: RSCLossSpec) -> Callable:
    """Build a pure `torch.fx`-traceable PerDatumLossFn for the given RSCLossSpec.

    All Python control flow is resolved at factory time so the returned function
    contains only static PyTorch tensor ops (required by `ServiceClient.create_custom_loss`).
    """
    use_sc = spec.use_score_centering
    use_tis = spec.use_tis
    tis_cap = float(spec.tis_cap)
    kl_mode = spec.kl_mode
    kl_beta = float(spec.kl_beta)
    aux_rho_cap = float(spec.aux_rho_cap)

    def _loss_fn(
        logprobs: torch.Tensor,
        mu_logprobs: torch.Tensor,
        aux_mu_logprobs: torch.Tensor,
        aux_weights: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        lp_act = logprobs[:, 0]
        lp_aux = logprobs[:, 1:]
        denom = torch.clamp(mask.sum(), min=1.0)

        # 1. Score function term: either centered (psi - E_mu[psi]) or raw (psi)
        if use_sc:
            mean_aux_lp = (aux_weights * lp_aux).sum(dim=-1)
            score_term = lp_act - mean_aux_lp
        else:
            score_term = lp_act

        # 2. Importance ratio & optional TIS cap
        log_rho = torch.clamp(lp_act - mu_logprobs, -20.0, 20.0)
        rho = torch.exp(log_rho)
        if use_tis:
            weight = torch.clamp(rho, max=tis_cap).detach()
        else:
            weight = torch.ones_like(rho)

        pg_loss = -(mask * weight * advantages * score_term).sum()

        # 3. Behavior-policy KL regularization (computed over auxiliary tokens from mu)
        aux_log_rho = torch.clamp(lp_aux - aux_mu_logprobs, -20.0, 20.0)
        aux_rho = torch.clamp(torch.exp(aux_log_rho), max=aux_rho_cap)

        # Diagnostic KL estimates (detached scalars for monitoring)
        rev_kl_est = (
            mask.unsqueeze(-1) * aux_weights * (aux_rho * aux_log_rho - aux_rho + 1.0)
        ).sum() / denom
        fwd_kl_est = (
            mask.unsqueeze(-1) * aux_weights * (aux_mu_logprobs - lp_aux)
        ).sum() / denom

        if kl_mode == "reverse" and kl_beta > 0.0:
            # grad D_KL(pi || mu) = E_mu[ rho * log(rho) * grad log pi ]
            rev_grad_w = (aux_weights * aux_rho * aux_log_rho).detach()
            kl_loss = kl_beta * (mask.unsqueeze(-1) * rev_grad_w * lp_aux).sum()
        elif kl_mode == "forward" and kl_beta > 0.0:
            # grad D_KL(mu || pi) = -E_mu[ grad log pi ]
            kl_loss = -kl_beta * (mask.unsqueeze(-1) * aux_weights * lp_aux).sum()
        else:
            kl_loss = torch.zeros_like(pg_loss)

        total_loss = (pg_loss + kl_loss) / denom
        mean_rho = (mask * rho).sum() / denom
        clip_frac = (mask * (rho > tis_cap).float()).sum() / denom

        metrics = {
            "custom/total_loss:mean": total_loss,
            "custom/pg_loss:mean": pg_loss / denom,
            "custom/kl_loss:mean": kl_loss / denom,
            "custom/mean_rho:mean": mean_rho,
            "custom/tis_clip_frac:mean": clip_frac,
            "custom/rev_kl_pi_mu:mean": rev_kl_est,
            "custom/fwd_kl_mu_pi:mean": fwd_kl_est,
        }
        return total_loss, metrics

    _loss_fn.__name__ = f"rsc_{spec.name}_loss"
    return _loss_fn


async def register_rsc_loss(
    service: tinker.ServiceClient,
    spec: RSCLossSpec,
) -> tinker.LossHandle:
    """Compile, validate, and register an RSCLossSpec with Tinker's ServiceClient."""
    fn = make_rsc_loss_fn(spec)
    return await service.create_custom_loss(fn, input_ranks=RSC_INPUT_RANKS)
