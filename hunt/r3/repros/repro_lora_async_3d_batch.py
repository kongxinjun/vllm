#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone 5-second GPU repro for BaseLinearLayerWithLoRA._apply_async_impl 3D bug.

Root cause (vllm/lora/layers/base_linear.py:259, exposed by default since #74600):
    num_tokens = x.size(0) if x.ndim == 2 else x.size(1)

When `x` has 3D shape `(B, S, H)` with `B > 1` (e.g. batched vision encoder or
transformers backend inputs), `num_tokens` is `S` instead of `B * S`.
`lora_output` is allocated as `(S, output_size)` while `x_2d = x.flatten(0, 1)`
and `output.flatten(0, 1)` have `B * S` rows, causing a crash or OOB write in
`punica_wrapper.add_lora_linear` / `output.add_(lora_result)`.

Run on any CUDA GPU (L4 / A100) in ~5 seconds:
    python hunt/r3/repros/repro_lora_async_3d_batch.py
"""

from __future__ import annotations

import sys

from hunt.r3.exp5_recent_seams import _probe_lora_async_3d


def main() -> int:
    res = _probe_lora_async_3d()
    print("Result:", res)
    return 0 if res.get("status") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
