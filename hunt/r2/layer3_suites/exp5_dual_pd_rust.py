# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Wave 2 Extension Slot] Experiment 5: Single-GPU Serial Dual-Instance P/D & EPD
+ Rust Frontend (`VLLM_USE_RUST_FRONTEND=1` vs `0`) Differential Suite.

Reserved for Wave 2 (H100 / A100 80GB):
  - Strictly serial startup (Prefill gpu_memory_utilization=0.35 -> wait /health
    -> Decode gpu_memory_utilization=0.35) to avoid concurrent profiling OOM.
  - NixlConnector with enable_kv_checksum=True + MultiConnector(Nixl+Offloading).
  - Rust vs Python frontend SSE/tool-call/multimodal/sleep differential checks.
"""

from __future__ import annotations

from typing import Any


def build_exp5_gpu_plan(profile: str) -> list[dict[str, Any]]:
    """Wave 2 placeholder: returns empty plan until Wave 2 activation."""
    return []
