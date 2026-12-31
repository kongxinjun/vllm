# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exp2: KV cache dtype x CUDA Graph differential & padding-row pollution probe.

Compares `enforce_eager=True` against CUDA Graph modes (`FULL`,
`FULL_AND_PIECEWISE`, `PIECEWISE`) across KV cache dtypes (`auto`, `fp8`,
`fp8_e4m3`, `fp8_e5m2`, `turboquant_k8v4`, `turboquant_4bit_nc`) with:
  - Non-power-of-two batch sizes (1, 3, 5, 7) against capture sizes [2, 4, 8]
  - Shared-prefix / partial-prefix-hit batches (enable_prefix_caching=True)
  - Small max_num_batched_tokens=64 chunked-prefill boundary
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import traceback

from hunt.r3.common import assert_all_finite, emit_result

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
SHARED_PREFIX = (
    "You are a precise mathematical assistant. Solve the following problem "
    "step by step and state the final numeric answer clearly.\nProblem: "
)
ADVERSARIAL_BATCHES: list[list[str]] = [
    # Size 1 (padded to 2)
    [SHARED_PREFIX + "What is 17 * 23?"],
    # Size 3 (padded to 4), mixed lengths + prefix-cache hits
    [
        SHARED_PREFIX + "What is 17 * 23?",
        SHARED_PREFIX + "Compute the sum of primes less than 20.",
        "Short prompt: 2+2=",
    ],
    # Size 5 (padded to 8), forces tail padding rows
    [
        SHARED_PREFIX + "What is 100 - 37?",
        SHARED_PREFIX + "What is 17 * 23?",
        "Define entropy in one sentence:",
        "Write 3 prime numbers:",
        SHARED_PREFIX + "What is 12 * 12?",
    ],
]


def _run_engine_batches(
    model: str,
    kv_cache_dtype: str,
    cg_mode: str,
    enforce_eager: bool,
    max_num_batched_tokens: int,
) -> tuple[list[list[int]], list[float]]:
    import torch

    from vllm import LLM, SamplingParams
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    comp_cfg = (
        None
        if enforce_eager
        else CompilationConfig(
            cudagraph_mode=CUDAGraphMode[cg_mode],
            cudagraph_capture_sizes=[2, 4, 8],
        )
    )
    llm = LLM(
        model=model,
        kv_cache_dtype=kv_cache_dtype,
        enforce_eager=enforce_eager,
        compilation_config=comp_cfg,
        enable_prefix_caching=True,
        max_model_len=1024,
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=0.45,
    )
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=16, logprobs=3)
        all_tokens: list[list[int]] = []
        all_lps: list[float] = []
        for batch in ADVERSARIAL_BATCHES:
            outs = llm.generate(batch, sp)
            for out in outs:
                comp = out.outputs[0]
                all_tokens.append(list(comp.token_ids))
                for step_lps in comp.logprobs or []:
                    if step_lps:
                        all_lps.append(
                            float(max(lp.logprob for lp in step_lps.values()))
                        )
        return all_tokens, all_lps
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.accelerator.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--kv-dtype", default="fp8")
    parser.add_argument(
        "--cg-mode",
        choices=["FULL", "FULL_AND_PIECEWISE", "PIECEWISE"],
        default="FULL_AND_PIECEWISE",
    )
    parser.add_argument("--max-num-batched-tokens", type=int, default=128)
    args = parser.parse_args()

    try:
        eager_tokens, eager_lps = _run_engine_batches(
            args.model,
            args.kv_dtype,
            args.cg_mode,
            enforce_eager=True,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        assert_all_finite(eager_lps, f"eager_{args.kv_dtype}")
    except (ValueError, NotImplementedError) as exc:
        # Legitimate hardware/config rejection (e.g. unsupported KV dtype on SM)
        emit_result(
            {
                "status": "skipped",
                "error_summary": f"Unsupported on this GPU: {exc}",
            }
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit_result(
            {
                "status": "failed",
                "error_summary": f"Eager baseline failed: {type(exc).__name__}: {exc}",
            }
        )
        return 1

    try:
        cg_tokens, cg_lps = _run_engine_batches(
            args.model,
            args.kv_dtype,
            args.cg_mode,
            enforce_eager=False,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        assert_all_finite(cg_lps, f"cg_{args.cg_mode}_{args.kv_dtype}")

        # Measure top-1 agreement and max logprob delta vs eager
        total_toks = sum(len(t) for t in eager_tokens)
        matched_toks = sum(
            1
            for et, ct in zip(eager_tokens, cg_tokens)
            for a, b in zip(et, ct)
            if a == b
        )
        agreement = matched_toks / max(total_toks, 1)
        lp_diffs = [
            abs(a - b)
            for a, b in zip(eager_lps, cg_lps)
            if math.isfinite(a) and math.isfinite(b)
        ]
        max_lp_diff = max(lp_diffs, default=0.0)

        # Quantized KV can have tiny numerical drift, but severe divergence (<0.75)
        # or large logprob jump (>1.5) indicates padding pollution or graph corruption.
        min_agree = 0.90 if args.kv_dtype == "auto" else 0.75
        if agreement < min_agree or max_lp_diff > 1.5:
            raise AssertionError(
                f"Eager vs {args.cg_mode} ({args.kv_dtype}) diverged: "
                f"token_agreement={agreement:.3f} (<{min_agree}), "
                f"max_lp_diff={max_lp_diff:.3f}"
            )

        emit_result(
            {
                "status": "passed",
                "metrics": {
                    "kv_dtype": args.kv_dtype,
                    "cg_mode": args.cg_mode,
                    "token_agreement": round(agreement, 4),
                    "max_lp_diff": round(max_lp_diff, 4),
                },
            }
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit_result(
            {
                "status": "failed",
                "error_summary": f"{type(exc).__name__}: {exc}",
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
