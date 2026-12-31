#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone 10-second repro for Candidate #2: Eagle3Qwen3ForCausalLM.load_weights.

Root cause (`vllm/model_executor/models/qwen3_eagle3.py:424`):
  `Eagle3Qwen3ForCausalLM.load_weights()` calls
  `loader.load_weights(model_weights.items(), mapper=mapper)` without `return`,
  discarding the `set[str]` of loaded parameter names and returning `None`.
  This silently disables `DefaultModelLoader` missing-weight validation for
  Qwen3 EAGLE-3 speculative decoding drafters.

Expected on unpatched `origin/main`: FAILS (RED) because `load_weights` returns
`None` instead of `set[str]`.
"""

from __future__ import annotations

import ast
import inspect
import sys


def main() -> int:
    from vllm.model_executor.models.qwen3_eagle3 import Eagle3Qwen3ForCausalLM

    src = inspect.getsource(Eagle3Qwen3ForCausalLM.load_weights)
    tree = ast.parse(src.lstrip())
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    returns_value = any(
        isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)
    )
    print(f"Eagle3Qwen3ForCausalLM.load_weights returns_value={returns_value}")
    if not returns_value:
        raise AssertionError(
            "BUG REPRODUCED: Eagle3Qwen3ForCausalLM.load_weights() discards "
            "loader.load_weights(...) and returns None, bypassing "
            "DefaultModelLoader missing-weight validation!"
        )
    print("PASS: Eagle3Qwen3ForCausalLM.load_weights() returns loaded parameter set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
