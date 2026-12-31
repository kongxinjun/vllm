# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exp3: LoRA x CUDA Graph / Prefix Caching / Mixed Batch / Dual-Stream diff.

Generates two distinct tiny synthetic PEFT adapters on disk in <0.5s, then runs:
  1. Mixed batch (base + adapter A + adapter B) under eager vs CUDA Graph
  2. Verifies adapter A != base, adapter B != base, adapter A != adapter B
     (catches silent LoRA skip or cross-adapter weight contamination)
  3. Verifies CUDA Graph matches eager (catches dual-stream / graph races)
  4. Tests `lora_version` prefix-cache key isolation (#77789)
"""

from __future__ import annotations

import argparse
import gc
import sys
import tempfile
import traceback
from pathlib import Path

from hunt.r3.common import (
    assert_all_finite,
    create_synthetic_lora_for_model,
    emit_result,
)

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "The capital of France is"


def _run_lora_pass(
    model: str,
    lora_a_dir: Path,
    lora_b_dir: Path,
    enforce_eager: bool,
    max_num_batched_tokens: int,
) -> dict[str, list[int]]:
    import torch

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model,
        enable_lora=True,
        max_loras=4,
        max_lora_rank=8,
        enable_prefix_caching=True,
        enforce_eager=enforce_eager,
        max_model_len=1024,
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=0.45,
    )
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=16, logprobs=2)
        req_a = LoRARequest("adapter_a", 1, str(lora_a_dir), lora_version="v1")
        req_b = LoRARequest("adapter_b", 2, str(lora_b_dir), lora_version="v1")

        # Mixed batch: base + adapter A + adapter B + base + adapter A
        prompts = [PROMPT] * 5
        lora_reqs = [None, req_a, req_b, None, req_a]
        outs = llm.generate(prompts, sp, lora_request=lora_reqs)

        tokens: list[list[int]] = []
        lps: list[float] = []
        for out in outs:
            comp = out.outputs[0]
            tokens.append(list(comp.token_ids))
            for step_lps in comp.logprobs or []:
                if step_lps:
                    lps.append(float(max(lp.logprob for lp in step_lps.values())))
        assert_all_finite(lps, f"lora_mixed_eager={enforce_eager}")

        # Verify identical requests in the same mixed batch stay consistent
        if tokens[0] != tokens[3]:
            raise AssertionError(
                f"Base requests diverged inside mixed LoRA batch: "
                f"{tokens[0][:6]} vs {tokens[3][:6]}"
            )
        if tokens[1] != tokens[4]:
            raise AssertionError(
                f"Adapter A requests diverged inside mixed LoRA batch: "
                f"{tokens[1][:6]} vs {tokens[4][:6]}"
            )

        # Verify LoRA actually applied (not silently skipped or cross-contaminated)
        if tokens[1] == tokens[0]:
            raise AssertionError(
                "Adapter A produced identical tokens to base (LoRA skipped?)"
            )
        if tokens[2] == tokens[0]:
            raise AssertionError(
                "Adapter B produced identical tokens to base (LoRA skipped?)"
            )
        if tokens[1] == tokens[2]:
            raise AssertionError(
                "Adapter A and Adapter B produced identical tokens (slot mixup?)"
            )

        # Prefix-cache lora_version isolation (#77789): same name, different version
        req_v2 = LoRARequest("adapter_a", 3, str(lora_b_dir), lora_version="v2")
        out_v2 = llm.generate([PROMPT], sp, lora_request=[req_v2])[0].outputs[0]
        v2_tokens = list(out_v2.token_ids)
        if v2_tokens == tokens[1]:
            raise AssertionError(
                "lora_version='v2' reused stale prefix cache from lora_version='v1'"
            )

        return {
            "base": tokens[0],
            "adapter_a": tokens[1],
            "adapter_b": tokens[2],
            "adapter_a_v2": v2_tokens,
        }
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.accelerator.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-num-batched-tokens", type=int, default=64)
    args = parser.parse_args()

    try:
        with tempfile.TemporaryDirectory(prefix="vllm_r3_lora_") as tmp:
            tmp_path = Path(tmp)
            lora_a = create_synthetic_lora_for_model(
                args.model, tmp_path / "lora_a", rank=8, seed=101, scale=2.5
            )
            lora_b = create_synthetic_lora_for_model(
                args.model, tmp_path / "lora_b", rank=8, seed=202, scale=2.5
            )

            eager_res = _run_lora_pass(
                args.model,
                lora_a,
                lora_b,
                enforce_eager=True,
                max_num_batched_tokens=args.max_num_batched_tokens,
            )
            cg_res = _run_lora_pass(
                args.model,
                lora_a,
                lora_b,
                enforce_eager=False,
                max_num_batched_tokens=args.max_num_batched_tokens,
            )

            mismatches = {}
            for key in ("base", "adapter_a", "adapter_b", "adapter_a_v2"):
                if eager_res[key] != cg_res[key]:
                    mismatches[key] = {
                        "eager": eager_res[key][:8],
                        "cudagraph": cg_res[key][:8],
                    }
            if mismatches:
                raise AssertionError(f"LoRA eager vs CUDA Graph mismatch: {mismatches}")

        emit_result(
            {
                "status": "passed",
                "metrics": {
                    "base_head": eager_res["base"][:4],
                    "adapter_a_head": eager_res["adapter_a"][:4],
                    "adapter_b_head": eager_res["adapter_b"][:4],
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
                "touched_files": ["vllm/lora/layers/base_linear.py"],
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
