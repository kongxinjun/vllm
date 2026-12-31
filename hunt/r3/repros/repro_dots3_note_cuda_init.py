#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone 5-second GPU repro for Candidate #3: dots3_note import-time CUDA init.

Root cause (`vllm/models/dots3_note/nvidia/audio_encoder.py:21-23`,
`vision_attention.py:21`, `attention.py:56`):
  Top-level imports of `vllm.vllm_flash_attn` and top-level evaluation of
  `_FLASH_ATTN_VERSION = 3 if is_fa_version_supported(3) else 2` can trigger
  CUDA initialization at module import time, breaking `fork` multiprocessing
  startup paths.

Run in a fresh subprocess on Colab L4/A100:
    python hunt/r3/repros/repro_dots3_note_cuda_init.py
"""

from __future__ import annotations

import sys


def main() -> int:
    import torch

    assert not torch.cuda.is_initialized(), "CUDA already initialized before import"
    import vllm.models.dots3_note  # noqa: F401

    if torch.cuda.is_initialized():
        raise AssertionError(
            "BUG REPRODUCED: importing vllm.models.dots3_note initialized CUDA!"
        )
    print("PASS: importing vllm.models.dots3_note did not initialize CUDA.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
