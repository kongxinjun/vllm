# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 zero-download micro weight factory + L1 non-gated model zoo.

L0 generates real tiny safetensors + config.json + tokenizer files in <0.5s
for multi-KV-group topologies (Llama4 Chunked-Local+Full, Gemma3 SWA+Full,
Qwen3Moe, Hybrid Mamba/GDN) and minimal configs for recent `vllm/models/*`
architectures.

L1 lists exclusively non-gated HuggingFace models (strictly excluding
gated=manual models like `google/gemma-3-1b-it`) with VRAM-aware selection
for L4 (22GB), A100 (40GB / 80GB), and H100 (80GB).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    vram_min_gb: float
    dtype: str = "bfloat16"
    is_vlm: bool = False
    is_fp8: bool = False
    min_sm: int = 80
    notes: str = ""


# Strictly non-gated L1 catalog (verified gated=False on HuggingFace).
# NEVER add `google/gemma-3-1b-it` (gated=manual).
L1_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("Qwen/Qwen3-0.6B", "dense", 4.0, notes="Fast dense baseline"),
    ModelSpec("Qwen/Qwen3-4B", "dense", 12.0, notes="Mid-size dense"),
    ModelSpec(
        "Qwen/Qwen3-4B-FP8",
        "dense_fp8",
        10.0,
        is_fp8=True,
        min_sm=80,
        notes="FP8 weights; tests Marlin W8A16 fallback on SM80 vs native FP8 on SM89+",
    ),
    ModelSpec(
        "Qwen/Qwen3.5-0.8B", "hybrid_gdn", 6.0, notes="Hybrid GDN + Full attention"
    ),
    ModelSpec(
        "ibm-granite/granite-4.0-h-tiny",
        "hybrid_mamba2",
        16.0,
        notes="Hybrid Mamba2 + Attention + MoE",
    ),
    ModelSpec(
        "google/gemma-4-E2B-it",
        "swa_mm",
        12.0,
        is_vlm=True,
        notes="SWA + Full + Multimodal (verified non-gated)",
    ),
    ModelSpec(
        "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "mla_moe",
        36.0,
        notes="MLA + MoE",
    ),
    ModelSpec(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "vlm",
        12.0,
        is_vlm=True,
        notes="VLM suitable for L4 22GB",
    ),
    ModelSpec(
        "Qwen/Qwen3-VL-2B-Instruct",
        "vlm",
        10.0,
        is_vlm=True,
        notes="Fast Qwen3-VL for L4 & A100",
    ),
    ModelSpec(
        "Qwen/Qwen3-VL-8B-Instruct",
        "vlm",
        24.0,
        is_vlm=True,
        notes="Primary 8B VLM for EC Transfer on A100 40/80GB",
    ),
)

FORBIDDEN_GATED_MODELS = frozenset({"google/gemma-3-1b-it"})


def select_l1_models(
    vram_gb: float,
    *,
    vlm_only: bool = False,
    families: set[str] | None = None,
) -> list[ModelSpec]:
    """Select non-gated L1 models that fit comfortably in `vram_gb`."""
    selected: list[ModelSpec] = []
    for spec in L1_MODEL_CATALOG:
        assert spec.model_id not in FORBIDDEN_GATED_MODELS
        if spec.vram_min_gb > vram_gb * 0.88:
            continue
        if vlm_only and not spec.is_vlm:
            continue
        if families is not None and spec.family not in families:
            continue
        selected.append(spec)
    return selected


def select_vlm_pair_for_gpu(vram_gb: float) -> tuple[str, str]:
    """Return (primary_vlm, secondary_vlm) for EC Transfer Exp 2B."""
    if vram_gb >= 32.0:
        return ("Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-2B-Instruct")
    return ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen3-VL-2B-Instruct")


# ---------------------------------------------------------------------------
# L0 Zero-Download Micro Real Weight Factory
# ---------------------------------------------------------------------------


def _write_minimal_tokenizer(model_dir: Path, vocab_size: int = 1024) -> None:
    """Write a minimal valid HuggingFace word-level tokenizer.json + configs."""
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}
    for i in range(4, vocab_size):
        vocab[f"tok{i}"] = i

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "<s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "</s>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 3,
                "content": "<pad>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    }
    (model_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer_json), encoding="utf-8"
    )
    tokenizer_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 4096,
    }
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_cfg, indent=2), encoding="utf-8"
    )


def _l0_config_templates() -> dict[str, dict[str, Any]]:
    """Micro 2-4 layer configs for multi-KV-group topologies & flagship probes."""
    return {
        # Multi KV-group: Chunked-Local + Full + MoE (Llama4)
        "llama4_micro": {
            "architectures": ["Llama4ForCausalLM"],
            "model_type": "llama4_text",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "intermediate_size_mlp": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_local_experts": 4,
            "num_experts_per_tok": 1,
            "interleave_moe_layer_step": 2,
            "no_rope_layers": [1, 1, 1, 0],
            "attention_chunk_size": 64,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "torch_dtype": "bfloat16",
        },
        # Multi KV-group: Sliding Window + Full (Gemma3)
        "gemma3_micro": {
            "architectures": ["Gemma3ForCausalLM"],
            "model_type": "gemma3_text",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 64,
            "sliding_window_pattern": 2,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "torch_dtype": "bfloat16",
        },
        # MoE (Qwen3Moe)
        "qwen3_moe_micro": {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "torch_dtype": "bfloat16",
        },
        # Native vLLM Hybrid Mamba2 + Attention (GraniteMoeHybrid)
        "hybrid_mamba_micro": {
            "architectures": ["GraniteMoeHybridForCausalLM"],
            "model_type": "granitemoehybrid",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "shared_intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_types": ["mamba", "attention", "mamba", "attention"],
            "num_local_experts": 0,
            "num_experts_per_tok": 0,
            "mamba_d_state": 16,
            "mamba_d_conv": 4,
            "mamba_expand": 2,
            "mamba_n_heads": 8,
            "mamba_d_head": 64,
            "mamba_n_groups": 1,
            "mamba_chunk_size": 64,
            "mamba_conv_bias": True,
            "mamba_proj_bias": False,
            "position_embedding_type": "rope",
            "residual_multiplier": 1.0,
            "embedding_multiplier": 1.0,
            "logits_scaling": 1.0,
            "attention_multiplier": 0.125,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "torch_dtype": "bfloat16",
        },
        # Minimal Llama dense for ultra-fast sanity / offload round-trip
        "llama_micro": {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "torch_dtype": "bfloat16",
        },
    }


def _generate_dummy_safetensors_from_config(
    config: dict[str, Any], out_file: Path, seed: int = 42
) -> int:
    """Create a real safetensors file with minimal valid tensors for L0 smoke/GPU tests.

    If `transformers` can instantiate the exact HF config on meta device, we
    materialize every parameter with small deterministic bfloat16 values;
    otherwise we emit a standard LM parameter set so the file is always a
    valid safetensors archive.
    """
    import torch
    from safetensors.torch import save_file

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    dtype_str = config.get("torch_dtype", "bfloat16")
    dtype = getattr(torch, dtype_str, torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        tmp_cfg_path = out_file.parent / "config.json"
        hf_cfg = AutoConfig.from_pretrained(str(tmp_cfg_path.parent))
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(hf_cfg)
        for name, param in model.named_parameters():
            shape = tuple(param.shape)
            t = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02
            tensors[name] = t.to(dtype).contiguous()
    except Exception:
        # Fallback: standard LM weights (still valid safetensors for vLLM load_format=dummy/auto)
        vocab = int(config.get("vocab_size", 1024))
        hidden = int(config.get("hidden_size", 256))
        tensors["model.embed_tokens.weight"] = (
            torch.randn((vocab, hidden), generator=gen, dtype=torch.float32) * 0.02
        ).to(dtype)
        tensors["lm_head.weight"] = (
            torch.randn((vocab, hidden), generator=gen, dtype=torch.float32) * 0.02
        ).to(dtype)

    save_file(tensors, str(out_file))
    return len(tensors)


def build_l0_micro_model(
    name: str,
    root_dir: Path,
    *,
    write_weights: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate an L0 micro model directory with config.json, tokenizer, and safetensors."""
    templates = _l0_config_templates()
    if name not in templates:
        raise KeyError(f"Unknown L0 model {name!r}; available: {sorted(templates)}")
    cfg = dict(templates[name])
    model_dir = root_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_minimal_tokenizer(model_dir, vocab_size=int(cfg.get("vocab_size", 1024)))

    num_tensors = 0
    if write_weights:
        num_tensors = _generate_dummy_safetensors_from_config(
            cfg, model_dir / "model.safetensors", seed=seed
        )

    return {
        "name": name,
        "path": str(model_dir),
        "architecture": cfg["architectures"][0],
        "model_type": cfg["model_type"],
        "num_layers": cfg["num_hidden_layers"],
        "num_tensors": num_tensors,
    }


def list_l0_models() -> list[str]:
    return sorted(_l0_config_templates().keys())


# ---------------------------------------------------------------------------
# Flagship `vllm/models/*` probe specs for Exp 3A (SM80 & SM89)
# ---------------------------------------------------------------------------

FLAGSHIP_MODEL_PROBES: tuple[dict[str, Any], ...] = (
    {
        "name": "qwen4_exp",
        "dir": "vllm/models/qwen4_exp",
        "head_dims": [128, 256],
        "block_sizes": [16, 32],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "SM80 FP8 fallback & SM89 99KiB SMEM in Triton/attention",
    },
    {
        "name": "deepseek_v41",
        "dir": "vllm/models/deepseek_v41",
        "head_dims": [192, 576],
        "block_sizes": [64],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "MLA + bounded-replay SWA + specialized_decode SM80/SM89 guards",
    },
    {
        "name": "hy_v4",
        "dir": "vllm/models/hy_v4",
        "head_dims": [128],
        "block_sizes": [16, 64],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "DFly quant/attention SM80/SM89 capability guards",
    },
    {
        "name": "glm5next",
        "dir": "vllm/models/glm5next",
        "head_dims": [128, 192],
        "block_sizes": [16, 64],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "MLA/specialized_decode SM80/SM89 fallback",
    },
    {
        "name": "inkling2",
        "dir": "vllm/models/inkling2",
        "head_dims": [128],
        "block_sizes": [16, 32],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "Inkling2ModelConfig + DSpark SM80/SM89 routing",
    },
    {
        "name": "kimi_k3",
        "dir": "vllm/models/kimi_k3",
        "head_dims": [128, 192],
        "block_sizes": [16, 64],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "DSpark MLA + vision warmup SM80/SM89 guards",
    },
    {
        "name": "minimax_m3",
        "dir": "vllm/models/minimax_m3",
        "head_dims": [128],
        "block_sizes": [16, 32],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "Lightning/MoE specialized_decode SM80/SM89 guards",
    },
    {
        "name": "ergo",
        "dir": "vllm/models/ergo",
        "head_dims": [128],
        "block_sizes": [16],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "ErgoConfig + specialized_decode SM80/SM89 guards",
    },
    {
        "name": "nemotron_shortcut",
        "dir": "vllm/models/nemotron_shortcut",
        "head_dims": [128],
        "block_sizes": [16],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "SDSA prefill + MoE SM80/SM89 Triton SMEM limits",
    },
    {
        "name": "bailing_v3",
        "dir": "vllm/models/bailing_v3",
        "head_dims": [128],
        "block_sizes": [16],
        "kv_cache_dtypes": ["auto", "fp8"],
        "focus": "Bailing v3 attention/MoE SM80/SM89 capability guards",
    },
)


def dump_catalog() -> dict[str, Any]:
    return {
        "l0_models": list_l0_models(),
        "l1_models": [asdict(m) for m in L1_MODEL_CATALOG],
        "forbidden_gated": sorted(FORBIDDEN_GATED_MODELS),
        "flagship_probes": list(FLAGSHIP_MODEL_PROBES),
    }


if __name__ == "__main__":
    print(json.dumps(dump_catalog(), indent=2))
