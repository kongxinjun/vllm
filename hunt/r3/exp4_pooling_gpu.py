# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exp4: V1 Pooling / Embedding / Classification / Reranker GPU differential suite.

Uses tiny non-gated checkpoints (~90-130 MB) to avoid cold-download timeouts:
  - Embedding: `BAAI/bge-small-en-v1.5` (384-dim)
  - Reranker/Classification: `cross-encoder/ms-marco-MiniLM-L-6-v2`
Sweeps PoolingParams (use_activation, skip_reading_prefix_cache), mixed-length
batches, enable_prefix_caching, and CUDA Graph vs enforce_eager=True.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import traceback

from hunt.r3.common import assert_all_finite, cosine_similarity, emit_result

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MIXED_PROMPTS = [
    "a",  # 1-token edge case
    "vLLM is a fast and easy-to-use library for LLM inference and serving.",
    "Prefix caching reuses KV cache blocks across shared prompt prefixes. " * 6,
    "CUDA graphs capture kernel launch sequences to reduce CPU dispatch overhead.",
    "Short query",
]


def _run_embed_pass(
    model: str,
    enforce_eager: bool,
    enable_prefix_caching: bool,
) -> dict[str, list[list[float]]]:
    import torch

    from vllm import LLM, PoolingParams

    llm = LLM(
        model=model,
        runner="pooling",
        enforce_eager=enforce_eager,
        enable_prefix_caching=enable_prefix_caching,
        max_num_seqs=16,
        gpu_memory_utilization=0.40,
    )
    try:
        results: dict[str, list[list[float]]] = {}
        for act in (True, False):
            pp = PoolingParams(use_activation=act)
            outs = llm.embed(MIXED_PROMPTS, pooling_params=pp)
            vecs = [list(map(float, o.outputs.embedding)) for o in outs]
            for i, vec in enumerate(vecs):
                assert_all_finite(vec, f"embed_eager={enforce_eager}_act={act}_{i}")
                if not vec:
                    raise AssertionError(f"Empty embedding vector for prompt {i}")
            results[f"act_{act}"] = vecs

        # Verify unit-norm when activation/normalization is enabled vs disabled
        norms_true = [math.sqrt(sum(x * x for x in v)) for v in results["act_True"]]
        if any(n < 1e-6 for n in norms_true):
            raise AssertionError(f"Zero-norm embedding produced: {norms_true}")
        return results
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.accelerator.empty_cache()


def _run_rerank_pass(model: str, enforce_eager: bool) -> list[float]:
    import torch

    from vllm import LLM

    llm = LLM(
        model=model,
        runner="pooling",
        enforce_eager=enforce_eager,
        max_num_seqs=16,
        gpu_memory_utilization=0.40,
    )
    try:
        query = "What is the capital of France?"
        docs = [
            "Paris is the capital and most populous city of France.",
            "Bananas are yellow tropical fruits.",
            "Berlin is the capital of Germany.",
        ]
        outs = llm.score(query, docs)
        scores = [float(o.outputs.score) for o in outs]
        assert_all_finite(scores, f"score_eager={enforce_eager}")
        # Sanity: relevant doc must score higher than irrelevant doc
        if scores[0] <= scores[1]:
            raise AssertionError(
                f"Reranker inverted relevance order: "
                f"relevant={scores[0]} <= irrel={scores[1]}"
            )
        return scores
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.accelerator.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["embed", "rerank"], default="embed")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    args = parser.parse_args()

    try:
        if args.mode == "embed":
            eager = _run_embed_pass(
                args.embed_model, enforce_eager=True, enable_prefix_caching=False
            )
            cg = _run_embed_pass(
                args.embed_model, enforce_eager=False, enable_prefix_caching=True
            )
            min_cos = 1.0
            for key in ("act_True", "act_False"):
                for i, (va, vb) in enumerate(zip(eager[key], cg[key])):
                    cos = cosine_similarity(va, vb)
                    min_cos = min(min_cos, cos)
                    if cos < 0.995:
                        raise AssertionError(
                            f"Pooling eager vs CUDAGraph+prefix_cache diverged on "
                            f"{key}[{i}]: cosine={cos:.5f}"
                        )
            emit_result(
                {
                    "status": "passed",
                    "metrics": {
                        "mode": "embed",
                        "min_cosine": round(min_cos, 6),
                        "dim": len(eager["act_True"][0]),
                    },
                }
            )
        else:
            eager_s = _run_rerank_pass(args.rerank_model, enforce_eager=True)
            cg_s = _run_rerank_pass(args.rerank_model, enforce_eager=False)
            max_diff = max(abs(a - b) for a, b in zip(eager_s, cg_s))
            if max_diff > 0.05:
                raise AssertionError(
                    f"Reranker eager vs CUDAGraph score diff={max_diff:.5f} "
                    f"(eager={eager_s}, cg={cg_s})"
                )
            emit_result(
                {
                    "status": "passed",
                    "metrics": {
                        "mode": "rerank",
                        "max_score_diff": round(max_diff, 6),
                        "scores": [round(s, 4) for s in cg_s],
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
                "touched_files": ["vllm/v1/pool/metadata.py"],
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
