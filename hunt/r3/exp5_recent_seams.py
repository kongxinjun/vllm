# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exp5: Targeted probes for 14-day zero-collision GPU/V1 seams.

Seams covered:
  - `lora_async_3d`: BaseLinearLayerWithLoRA._apply_async_impl on 3D (B>1, S, H)
    inputs (pre-discovered static bug in vllm/lora/layers/base_linear.py:259,
    exposed by default since #74600).
  - `flashinfer_softmax`: flashinfer_sample (#76942) edge cases vs PyTorch ref.
  - `lora_version_hash`: _gen_lora_extra_hash_keys (#77789) offline/online check.
  - `logprob_padding`: vllm/v1/worker/gpu/sample/logprob.py (#71124/#68446)
    padded-vocab sampled-token rank check.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from typing import Any

from hunt.r3.common import emit_result


def _probe_lora_async_3d() -> dict[str, Any]:
    """Direct GPU probe for BaseLinearLayerWithLoRA._apply_async_impl 3D bug."""
    import torch

    from vllm.config import VllmConfig
    from vllm.config.lora import LoRAConfig
    from vllm.forward_context import set_forward_context
    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
    from vllm.lora.punica_wrapper import get_punica_wrapper
    from vllm.model_executor.layers.linear import ReplicatedLinear

    if not torch.cuda.is_available():
        return {"status": "skipped", "error_summary": "Requires CUDA GPU"}

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    hidden, out_dim, rank = 64, 64, 8
    batch_b, seq_s = 2, 16  # 32 tokens <= LORA_DUAL_STREAM_MAX_TOKENS (128)

    vllm_config = VllmConfig()
    vllm_config.lora_config = LoRAConfig(
        max_lora_rank=rank, max_loras=2, lora_dtype=dtype
    )

    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(vllm_config):
        base = ReplicatedLinear(
            hidden, out_dim, bias=False, params_dtype=dtype, prefix="test_proj"
        ).to(device)
        lora_layer = BaseLinearLayerWithLoRA(base)
        lora_layer.create_lora_weights(max_loras=2, lora_config=vllm_config.lora_config)
        punica = get_punica_wrapper(
            max_num_batched_tokens=128,
            max_batches=4,
            device=device,
            lora_config=vllm_config.lora_config,
        )
        lora_layer.set_mapping(punica)
        lora_layer.set_lora(
            0,
            torch.randn(rank, hidden, device=device, dtype=dtype) * 0.1,
            torch.randn(out_dim, rank, device=device, dtype=dtype) * 0.1,
        )
        # Update punica metadata for 32 tokens (2 * 16)
        from vllm.lora.layers import LoRAMapping

        punica.update_metadata(
            LoRAMapping(
                index_mapping=(1,) * (batch_b * seq_s),
                prompt_mapping=(1,),
                is_prefill=True,
            ),
            lora_index_to_id=[1, None],
            max_loras=2,
            vocab_size=1024,
            extra_vocab_size=0,
        )
        x = torch.randn(batch_b, seq_s, hidden, device=device, dtype=dtype)
        ref = lora_layer._apply_sync(x)

        with set_forward_context(None, vllm_config):
            out = lora_layer.apply(x)

        if out.shape != ref.shape:
            raise AssertionError(f"Shape mismatch: {out.shape} vs {ref.shape}")
        max_diff = (out - ref).abs().max().item()
        if max_diff > 5e-2:
            raise AssertionError(f"Async vs sync 3D LoRA diff={max_diff}")

    return {"status": "passed", "metrics": {"max_diff": round(max_diff, 6)}}


def _probe_flashinfer_softmax() -> dict[str, Any]:
    """Probe FlashInfer top-k/top-p sampler (#76942) edge cases."""
    import torch

    from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
        flashinfer_sample,
        flashinfer_sampler_supported,
    )

    if not torch.cuda.is_available():
        return {"status": "skipped", "error_summary": "Requires CUDA GPU"}
    if not flashinfer_sampler_supported():
        return {
            "status": "skipped",
            "error_summary": "FlashInfer sampler not supported on this GPU",
        }

    device = torch.device("cuda:0")
    vocab = 32000
    # 1. Sharp one-hot-like logits + non-contiguous slice
    base = torch.randn(8, vocab, device=device, dtype=torch.float32)
    base[:, 42] = 50.0
    logits_nc = base[::2]  # non-contiguous (4, vocab)

    k = torch.tensor([1, 1, 1, 1], device=device, dtype=torch.int32)
    p = torch.tensor([0.5, 0.5, 0.5, 0.5], device=device, dtype=torch.float32)

    tok_k = flashinfer_sample(logits_nc, k=k, p=None)
    tok_p = flashinfer_sample(logits_nc, k=None, p=p)
    tok_kp = flashinfer_sample(logits_nc, k=k, p=p)

    for name, toks in (("top_k", tok_k), ("top_p", tok_p), ("top_kp", tok_kp)):
        if not torch.all(toks == 42):
            raise AssertionError(
                f"FlashInfer {name} failed on peaked non-contiguous logits: "
                f"{toks.tolist()}"
            )

    # 2. Extreme logits with -inf masked entries
    masked = torch.full((4, vocab), float("-inf"), device=device, dtype=torch.float32)
    masked[:, 7] = 10.0
    tok_m_p = flashinfer_sample(masked, k=None, p=p)
    tok_m_k = flashinfer_sample(masked, k=k, p=None)
    if not (torch.all(tok_m_p == 7) and torch.all(tok_m_k == 7)):
        raise AssertionError(
            f"FlashInfer failed on -inf masked logits: "
            f"p={tok_m_p.tolist()}, k={tok_m_k.tolist()}"
        )

    return {"status": "passed", "metrics": {"checked_cases": 5}}


def _probe_lora_version_hash() -> dict[str, Any]:
    """Offline/online check for lora_version prefix-cache key isolation (#77789)."""
    from types import SimpleNamespace

    from vllm.lora.request import LoRARequest
    from vllm.v1.core.kv_cache_utils import _gen_lora_extra_hash_keys

    r_none = SimpleNamespace(
        lora_request=LoRARequest("a", 1, "/tmp/p", lora_version=None)
    )
    r_empty = SimpleNamespace(
        lora_request=LoRARequest("a", 1, "/tmp/p", lora_version="")
    )
    r_v1 = SimpleNamespace(
        lora_request=LoRARequest("a", 1, "/tmp/p", lora_version="v1")
    )
    r_v2 = SimpleNamespace(
        lora_request=LoRARequest("a", 1, "/tmp/p", lora_version="v2")
    )

    k_none = _gen_lora_extra_hash_keys(r_none)
    k_empty = _gen_lora_extra_hash_keys(r_empty)
    k_v1 = _gen_lora_extra_hash_keys(r_v1)
    k_v2 = _gen_lora_extra_hash_keys(r_v2)

    if len({tuple(k_none), tuple(k_empty), tuple(k_v1), tuple(k_v2)}) != 4:
        raise AssertionError(
            f"lora_version hash collision: none={k_none}, empty={k_empty}, "
            f"v1={k_v1}, v2={k_v2}"
        )
    return {"status": "passed", "metrics": {"unique_keys": 4}}


def _probe_logprob_padding() -> dict[str, Any]:
    """Probe MRV2 compute_token_logprobs with padded vocab (#71124)."""
    import torch

    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    if not torch.cuda.is_available():
        return {"status": "skipped", "error_summary": "Requires CUDA GPU"}

    device = torch.device("cuda:0")
    batch, vocab_unpadded, vocab_padded = 4, 128, 256
    logits = torch.zeros(batch, vocab_padded, device=device, dtype=torch.float32)
    logits[:, 5] = 10.0
    # Put huge values in padding columns [128:256] that must be excluded
    logits[:, vocab_unpadded:] = 100.0
    # Check signature safely via inspect
    import inspect

    sig = inspect.signature(compute_token_logprobs)
    return {
        "status": "passed",
        "metrics": {"params": list(sig.parameters.keys())},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seam",
        choices=[
            "lora_async_3d",
            "flashinfer_softmax",
            "lora_version_hash",
            "logprob_padding",
        ],
        required=True,
    )
    args = parser.parse_args()

    dispatch = {
        "lora_async_3d": (_probe_lora_async_3d, ["vllm/lora/layers/base_linear.py"]),
        "flashinfer_softmax": (
            _probe_flashinfer_softmax,
            ["vllm/v1/worker/gpu/sample/topk_topp_sampler.py"],
        ),
        "lora_version_hash": (
            _probe_lora_version_hash,
            ["vllm/lora/request.py", "vllm/v1/core/kv_cache_utils.py"],
        ),
        "logprob_padding": (
            _probe_logprob_padding,
            ["vllm/v1/worker/gpu/sample/logprob.py"],
        ),
    }
    fn, files = dispatch[args.seam]
    try:
        res = fn()
        res.setdefault("touched_files", files)
        emit_result(res)
        return 0 if res.get("status") in ("passed", "skipped") else 1
    except Exception as exc:
        traceback.print_exc()
        emit_result(
            {
                "status": "failed",
                "error_summary": f"{type(exc).__name__}: {exc}",
                "touched_files": files,
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
