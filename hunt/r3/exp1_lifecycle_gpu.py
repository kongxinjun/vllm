# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exp1: Engine lifecycle stateful adversarial suite on real single GPU.

Tests interleaved sleep(level=0/1/2), release_kv_cache_memory(), wake_up(tags),
reset_prefix_cache(), AsyncLLM pause_generation(mode="wait"|"abort"),
resume_generation(), and mid-flight request abort under enable_prefix_caching=True
and CUDA Graphs.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import math
import sys
import traceback
from typing import Any

from hunt.r3.common import assert_all_finite, emit_result

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "Explain the difference between a process and a thread in three concise sentences:",
    "Write a Python function to compute the nth Fibonacci number:\n```python\n",
    "List four properties of a balanced binary search tree:\n1.",
    "Summarize why prefix caching speeds up LLM serving:",
]


def _extract_greedy_signature(
    outputs: list[Any],
) -> tuple[list[list[int]], list[float]]:
    token_lists: list[list[int]] = []
    top_lps: list[float] = []
    for out in outputs:
        comp = out.outputs[0]
        token_lists.append(list(comp.token_ids))
        for step_lps in comp.logprobs or []:
            if step_lps:
                top_val = max(lp.logprob for lp in step_lps.values())
                top_lps.append(float(top_val))
    return token_lists, top_lps


def _run_sleep_wake(model: str, max_model_len: int) -> dict[str, Any]:
    import torch

    from vllm import LLM, SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=24, logprobs=3)
    llm = LLM(
        model=model,
        enable_sleep_mode=True,
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        max_num_seqs=16,
        gpu_memory_utilization=0.45,
        enforce_eager=False,
    )
    try:
        base_outs = llm.generate(PROMPTS, sp)
        base_tokens, base_lps = _extract_greedy_signature(base_outs)
        assert_all_finite(base_lps, "exp1_baseline_logprobs")
        torch.accelerator.synchronize()
        mem_before = torch.accelerator.memory_allocated()

        # Cycle 1: level=1 sleep -> staged wake_up(weights -> kv_cache)
        llm.sleep(level=1)
        awake_partial = llm.wake_up(tags=["weights"])
        awake_full = llm.wake_up(tags=["kv_cache"])
        if not awake_full:
            raise AssertionError(
                f"wake_up(tags=['kv_cache']) returned {awake_full!r} "
                f"(partial={awake_partial!r})"
            )
        after_l1 = llm.generate(PROMPTS, sp)
        l1_tokens, l1_lps = _extract_greedy_signature(after_l1)
        assert_all_finite(l1_lps, "exp1_after_l1_logprobs")
        if l1_tokens != base_tokens:
            raise AssertionError(
                f"Post-sleep(level=1) greedy token mismatch: "
                f"base={base_tokens[0][:8]} vs after={l1_tokens[0][:8]}"
            )

        # Cycle 2: level=0 sleep -> release_kv_cache_memory -> staged wake_up
        llm.sleep(level=0, mode="wait")
        llm.release_kv_cache_memory()
        llm.wake_up(tags=["kv_cache"])
        awake_sched = llm.wake_up(tags=["scheduling"])
        if not awake_sched:
            raise AssertionError(
                f"wake_up(tags=['scheduling']) after level=0 returned {awake_sched!r}"
            )
        after_l0 = llm.generate(PROMPTS, sp)
        l0_tokens, l0_lps = _extract_greedy_signature(after_l0)
        assert_all_finite(l0_lps, "exp1_after_l0_logprobs")
        if l0_tokens != base_tokens:
            raise AssertionError(
                f"Post-release_kv_cache_memory greedy mismatch: "
                f"base={base_tokens[0][:8]} vs after={l0_tokens[0][:8]}"
            )

        # Cycle 3: reset_prefix_cache() must return True when idle
        reset_ok = llm.reset_prefix_cache()
        if reset_ok is not True:
            raise AssertionError(
                f"reset_prefix_cache() returned {reset_ok!r} when engine is idle"
            )
        after_reset = llm.generate(PROMPTS, sp)
        r_tokens, r_lps = _extract_greedy_signature(after_reset)
        assert_all_finite(r_lps, "exp1_after_reset_logprobs")
        if r_tokens != base_tokens:
            raise AssertionError("Post-reset_prefix_cache greedy token mismatch")

        torch.accelerator.synchronize()
        mem_after = torch.accelerator.memory_allocated()
        leak_mb = round((mem_after - mem_before) / (1024**2), 2)
        if leak_mb > 256.0:
            raise AssertionError(
                f"Potential VRAM leak across sleep/wake: +{leak_mb} MiB"
            )

        # Cycle 4: level=2 sleep + wake_up stability check (weights discarded)
        llm.sleep(level=2)
        awake_l2 = llm.wake_up()
        if not awake_l2:
            raise AssertionError(f"wake_up() after level=2 returned {awake_l2!r}")

        return {
            "status": "passed",
            "metrics": {
                "leak_mb": leak_mb,
                "cycles_passed": 4,
                "baseline_tokens_0": len(base_tokens[0]),
            },
        }
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.accelerator.empty_cache()


async def _run_async_pause_abort(model: str, max_model_len: int) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    args = AsyncEngineArgs(
        model=model,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        max_model_len=max_model_len,
        max_num_seqs=16,
        gpu_memory_utilization=0.45,
        enforce_eager=False,
    )
    engine = AsyncLLM.from_engine_args(args)
    try:
        sp_short = SamplingParams(temperature=0.0, max_tokens=20, logprobs=2)
        sp_long = SamplingParams(temperature=0.0, max_tokens=96)

        async def collect(req_id: str, prompt: str, sp: SamplingParams) -> list[int]:
            final = None
            async for out in engine.generate(prompt, sp, request_id=req_id):
                final = out
            assert final is not None
            for step_lps in final.outputs[0].logprobs or []:
                for lp in step_lps.values():
                    if not math.isfinite(lp.logprob):
                        raise AssertionError(f"Non-finite logprob in {req_id}")
            return list(final.outputs[0].token_ids)

        base = await collect("base-0", PROMPTS[0], sp_short)

        # Launch 4 concurrent long requests; abort 2 mid-flight while pausing (wait).
        tasks = [
            asyncio.create_task(
                collect(f"flight-{i}", PROMPTS[i % len(PROMPTS)], sp_long)
            )
            for i in range(4)
        ]
        await asyncio.sleep(0.05)
        await engine.abort("flight-1")
        await engine.abort("flight-3")
        await engine.pause_generation(mode="wait")
        await engine.resume_generation()
        await asyncio.gather(*tasks, return_exceptions=True)

        # Launch 4 more and pause(mode="abort") -> resume -> reset_prefix_cache
        tasks2 = [
            asyncio.create_task(
                collect(f"abort-{i}", PROMPTS[i % len(PROMPTS)], sp_long)
            )
            for i in range(4)
        ]
        await asyncio.sleep(0.05)
        await engine.pause_generation(mode="abort")
        await engine.resume_generation()
        await asyncio.gather(*tasks2, return_exceptions=True)

        reset_ok = await engine.reset_prefix_cache()
        if reset_ok is not True:
            raise AssertionError(
                f"AsyncLLM reset_prefix_cache() returned {reset_ok!r} "
                "after pause(abort)"
            )

        after = await collect("after-0", PROMPTS[0], sp_short)
        if after != base:
            raise AssertionError(
                f"Post pause/abort greedy mismatch: "
                f"base={base[:8]} vs after={after[:8]}"
            )
        return {
            "status": "passed",
            "metrics": {"base_len": len(base), "reset_ok": reset_ok},
        }
    finally:
        engine.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["sleep_wake", "async_pause_abort"], default="sleep_wake"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-model-len", type=int, default=1024)
    args = parser.parse_args()

    try:
        if args.mode == "sleep_wake":
            res = _run_sleep_wake(args.model, args.max_model_len)
        else:
            res = asyncio.run(_run_async_pause_abort(args.model, args.max_model_len))
        emit_result(res)
        return 0
    except Exception as exc:
        traceback.print_exc()
        emit_result(
            {
                "status": "failed",
                "error_summary": f"{type(exc).__name__}: {exc}",
                "touched_files": [
                    "vllm/v1/worker/gpu_worker.py",
                    "vllm/v1/engine/core.py",
                ],
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
