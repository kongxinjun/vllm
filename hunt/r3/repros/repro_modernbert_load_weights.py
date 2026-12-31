#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone 10-second repro for Candidate #1: ModernBertForSequenceClassification.

Root cause (`vllm/model_executor/models/modernbert.py:390-412`):
  `ModernBertForSequenceClassification.load_weights()` discards the `set[str]`
  returned by `self.model.load_weights(...)` and implicitly returns `None`.
  Because `DefaultModelLoader` enables strict missing-weight tracking only when
  `loaded_weights is not None` (`default_loader.py:588`), missing or corrupted
  weights (e.g. `classifier.weight`, `head.dense.weight`, or backbone layers)
  are silently left randomly initialized with zero error.

Expected on unpatched `origin/main`: FAILS (RED) because `load_weights` returns
`None` instead of `set[str]`.
"""

from __future__ import annotations

import sys


def main() -> int:
    import torch
    from transformers import ModernBertConfig

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.pooler import PoolerConfig
    from vllm.model_executor.models.modernbert import (
        ModernBertForSequenceClassification,
    )

    hf_cfg = ModernBertConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_labels=2,
        global_attn_every_n_layers=1,
    )
    model_cfg = ModelConfig.model_construct(
        model="modernbert-micro",
        tokenizer="modernbert-micro",
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        dtype=torch.float32,
        head_dtype=torch.float32,
        pooler_config=PoolerConfig(seq_pooling_type="CLS"),
        quantization=None,
    )
    vllm_cfg = VllmConfig(model_config=model_cfg)

    with set_current_vllm_config(vllm_cfg):
        model = ModernBertForSequenceClassification(vllm_config=vllm_cfg)

    # Build a checkpoint missing `classifier.weight` to test missing-weight tracking.
    weights = []
    for name, param in model.named_parameters():
        if name == "classifier.weight":
            continue
        ckpt_name = (
            "head." + name[len("pooling.") :] if name.startswith("pooling.") else name
        )
        weights.append((ckpt_name, torch.zeros_like(param)))

    loaded = model.load_weights(weights)
    print(f"ModernBertForSequenceClassification.load_weights() returned: {loaded!r}")
    if loaded is None:
        raise AssertionError(
            "BUG REPRODUCED: ModernBertForSequenceClassification.load_weights() "
            "returned None, bypassing DefaultModelLoader missing-weight checks!"
        )
    missing = set(dict(model.named_parameters()).keys()) - loaded
    assert "classifier.weight" in missing, (
        f"Expected missing classifier.weight: {missing}"
    )
    print("PASS: missing weight properly detected:", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
