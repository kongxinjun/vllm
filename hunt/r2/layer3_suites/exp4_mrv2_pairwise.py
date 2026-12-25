# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Wave 2 Extension Slot] Experiment 4: H100 MRV2 2-way Pairwise Feature Matrix.

Reserved for Wave 2 (after clearing the 4-PR threshold in Wave 1):
  - 6 model families (Dense / GDN / Mamba2 / SWA+MM / MLA+MoE / VLM)
  - Compilation/CUDAGraph modes (FULL_AND_PIECEWISE, PIECEWISE, FULL_DECODE_ONLY,
    BREAKABLE_CUDAGRAPH, EncoderCudaGraph)
  - Orthogonal features (async_scheduling, fp8 KV, SpecDecode ngram/suffix/eagle3,
    LoRA, xgrammar, sleep/wake)
  - VLLM_GPU_SYNC_CHECK=error + check_first_divergence (BATCH_INVARIANT=0).
"""

from __future__ import annotations

from typing import Any


def build_exp4_gpu_plan(profile: str) -> list[dict[str, Any]]:
    """Wave 2 placeholder: returns empty plan until Wave 2 activation."""
    return []
