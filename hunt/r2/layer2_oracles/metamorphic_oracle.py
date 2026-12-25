# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M2/M3/M4/M5 Metamorphic & numerical fidelity oracle.

Important:
- NEVER enable `VLLM_BATCH_INVARIANT=1` globally (it overrides aten::mm/linear/
  softmax/bmm with custom Triton kernels and disables FA4/split-K/TF32/AOT).
- Only enable `VLLM_BATCH_INVARIANT=1` explicitly inside isolated pure KV-copy
  round-trip fidelity subtests via `kv_copy_fidelity_env(batch_invariant=True)`.

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DivergenceReport:
    ok: bool
    reason: str = ""
    first_diff_pos: int | None = None
    baseline_token: int | None = None
    actual_token: int | None = None
    max_abs_logprob_diff: float = 0.0


def kv_copy_fidelity_env(*, batch_invariant: bool = False) -> dict[str, str]:
    """Return env overrides for pure KV copy fidelity tests (opt-in BI only)."""
    if batch_invariant:
        return {"VLLM_BATCH_INVARIANT": "1"}
    return {}


def assert_finite_tensor(tensor: Any, name: str = "tensor") -> None:
    """Assert a torch tensor contains zero NaN and zero Inf values."""
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for {name}, got {type(tensor)}")
    if tensor.numel() == 0:
        return
    if tensor.is_floating_point():
        nan_cnt = int(torch.isnan(tensor).sum().item())
        inf_cnt = int(torch.isinf(tensor).sum().item())
        if nan_cnt > 0 or inf_cnt > 0:
            raise AssertionError(
                f"{name} has non-finite values: nan={nan_cnt}, inf={inf_cnt}, "
                f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
            )


def compare_greedy_outputs(
    baseline: Any,
    actual: Any,
    *,
    params: Any = None,
    logprob_atol: float = 0.25,
    greedy_atol: float = 0.25,
    exact_tokens: bool = False,
    context: str = "metamorphic",
) -> DivergenceReport:
    """Compare two vLLM `RequestOutput` objects using upstream `check_first_divergence`
    when available, with fallback to token + logprob finite comparison.
    """
    base_comp = baseline.outputs[0]
    act_comp = actual.outputs[0]

    # Always check logprobs for NaN/Inf first
    for side, comp in (("baseline", base_comp), ("actual", act_comp)):
        if comp.logprobs:
            for step_idx, lp_dict in enumerate(comp.logprobs):
                if lp_dict is None:
                    continue
                for tok_id, lp in lp_dict.items():
                    val = lp.logprob if hasattr(lp, "logprob") else float(lp)
                    if not math.isfinite(val):
                        return DivergenceReport(
                            ok=False,
                            reason=f"{context} ({side}): non-finite logprob {val} at step {step_idx}, tok={tok_id}",
                        )

    base_ids: Sequence[int] = base_comp.token_ids
    act_ids: Sequence[int] = act_comp.token_ids
    first_diff = next(
        (i for i, (a, b) in enumerate(zip(base_ids, act_ids)) if a != b),
        None,
    )
    if first_diff is None and len(base_ids) != len(act_ids):
        return DivergenceReport(
            ok=False,
            reason=f"{context}: length mismatch baseline={len(base_ids)} vs actual={len(act_ids)}",
            first_diff_pos=min(len(base_ids), len(act_ids)),
        )

    if exact_tokens:
        if first_diff is not None:
            return DivergenceReport(
                ok=False,
                reason=(
                    f"{context}: exact token mismatch at pos={first_diff} "
                    f"(baseline={base_ids[first_diff]}, actual={act_ids[first_diff]})"
                ),
                first_diff_pos=first_diff,
                baseline_token=base_ids[first_diff],
                actual_token=act_ids[first_diff],
            )
        return DivergenceReport(ok=True)

    # Delegate to upstream accuracy_utils.check_first_divergence when params provided
    if params is not None and first_diff is not None:
        try:
            from tests.v1.e2e.general.accuracy_utils import (
                AccuracyTolerance,
                check_first_divergence,
            )

            tol = AccuracyTolerance(
                logprob_atol=logprob_atol,
                greedy_atol=greedy_atol,
            )
            check_first_divergence(baseline, actual, params, tol, context)
            return DivergenceReport(
                ok=True,
                first_diff_pos=first_diff,
                baseline_token=base_ids[first_diff],
                actual_token=act_ids[first_diff],
            )
        except AssertionError as exc:
            return DivergenceReport(
                ok=False,
                reason=str(exc),
                first_diff_pos=first_diff,
                baseline_token=base_ids[first_diff],
                actual_token=act_ids[first_diff],
            )
        except ImportError:
            pass

    # Fallback: check logprob delta at shared prefix or first divergence
    max_diff = 0.0
    if base_comp.logprobs and act_comp.logprobs:
        for lp0, lp1 in zip(base_comp.logprobs, act_comp.logprobs):
            if not lp0 or not lp1:
                continue
            shared = set(lp0) & set(lp1)
            for tok in shared:
                v0 = (
                    lp0[tok].logprob
                    if hasattr(lp0[tok], "logprob")
                    else float(lp0[tok])
                )
                v1 = (
                    lp1[tok].logprob
                    if hasattr(lp1[tok], "logprob")
                    else float(lp1[tok])
                )
                max_diff = max(max_diff, abs(v0 - v1))

    if first_diff is not None and max_diff > greedy_atol:
        return DivergenceReport(
            ok=False,
            reason=(
                f"{context}: divergence at pos={first_diff} "
                f"(baseline={base_ids[first_diff]}, actual={act_ids[first_diff]}), "
                f"max_logprob_diff={max_diff:.4f} > {greedy_atol}"
            ),
            first_diff_pos=first_diff,
            baseline_token=base_ids[first_diff],
            actual_token=act_ids[first_diff],
            max_abs_logprob_diff=max_diff,
        )

    return DivergenceReport(ok=True, max_abs_logprob_diff=max_diff)
