# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment 3: A100 (SM80) & L4 (SM89) Architecture Blindspot & CPU Contract Scan.

Strictly avoids `vllm/kernels/helion` and unreachable M=0 / bad-stride kernel fuzzing.
Focuses on:
  - exp3a: `vllm/models/*` flagship architecture probes on SM80 (no native FP8 TC)
           and SM89 (99 KiB SMEM limit) using L0 2-layer weights: model init,
           KV cache validation, prefill/decode, FULL_AND_PIECEWISE CUDA Graph
           capture/replay, and BF16 vs FP8 KV / cross-attention-backend checks.
  - exp3b: Curated cross-architecture upstream pytest sweep (per-file isolated
           timeouts + automatic crash_classifier triage).
  - exp3c: Zero-weight CPU contract scan (runnable on Mac & Colab CPU):
           1) Import-time CUDA side-effect scan over recent `vllm/models/*` modules;
           2) `with torch.device("meta"):` batch construction of recent configs;
           3) L0 micro model generation smoke test.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pkgutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from hunt.r2.layer1_infra.model_zoo import (
    FLAGSHIP_MODEL_PROBES,
    build_l0_micro_model,
    list_l0_models,
)
from hunt.r2.layer1_infra.proc_sandbox import python_module_cmd
from hunt.r2.layer2_oracles.metamorphic_oracle import (
    compare_greedy_outputs,
)
from hunt.r2.layer2_oracles.sync_oracle import sync_check_env

CURATED_PYTEST_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "id": "attention_backends",
        "path": "tests/v1/attention/test_attention_backends.py",
        "timeout_s": 240,
    },
    {
        "id": "mla_backends",
        "path": "tests/v1/attention/test_mla_backends.py",
        "timeout_s": 240,
    },
    {
        "id": "sparse_mla_backends",
        "path": "tests/v1/attention/test_sparse_mla_backends.py",
        "timeout_s": 240,
    },
    {
        "id": "sparse_swa_warmup_keys",
        "path": "tests/v1/attention/test_sparse_swa_warmup_keys.py",
        "timeout_s": 120,
    },
    {
        "id": "cudagraph",
        "path": "tests/v1/cudagraph/",
        "timeout_s": 240,
    },
    {
        "id": "vit_cudagraph",
        "path": "tests/models/multimodal/generation/test_vit_cudagraph.py",
        "timeout_s": 180,
    },
    {
        "id": "fp8_dequant",
        "path": "tests/quantization/test_fp8_dequant.py",
        "timeout_s": 180,
    },
)

# Architectures whose import-time CUDA init is tracked by Open PR #74655
KNOWN_PR_74655_ARCHS = frozenset(
    {
        "DeepseekV32ForCausalLM",
        "DeepseekV32MTPModel",
        "GlmMoeDsaForCausalLM",
        "Dots3NoteForCausalLM",
        "Dots3NoteMTPModel",
        "HYV4ForCausalLM",
        "HYV4MTPModel",
        "HYV4DFlyModel",
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
        "MistralLarge4ForCausalLM",
        "MistralLarge4DSparkModel",
        "K3DSparkModel",
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
        "MiniMaxM3MTP",
        "DSparkMiniMaxDraftModel",
    }
)

# 7 non-#74655 architectures suspected of import-time CUDA init on origin/main
NON_74655_CUDA_INIT_TARGETS: tuple[tuple[str, str, str], ...] = (
    (
        "MuseSparkDSparkModel",
        "vllm.models.muse_spark.common.ops.fused_rmsnorm",
        "top-level flashinfer.norm import",
    ),
    (
        "MuseSparkForConditionalGeneration",
        "vllm.models.muse_spark.common.omni",
        "top-level vllm.compilation.backends import",
    ),
    (
        "BeamForCausalLM",
        "vllm.model_executor.models.qwen3_dflash2",
        "top-level vllm.compilation.backends import",
    ),
    (
        "DFlash2BeamDraftModel",
        "vllm.model_executor.models.qwen3_dflash2",
        "top-level vllm.compilation.backends import",
    ),
    (
        "DFlash2DraftModel",
        "vllm.model_executor.models.qwen3_dflash2",
        "top-level vllm.compilation.backends import",
    ),
    (
        "DFlash2RicursiveDraftModel",
        "vllm.model_executor.models.qwen3_dflash2",
        "top-level vllm.compilation.backends import",
    ),
    (
        "LiLiCorrDraftModel",
        "vllm.model_executor.models.lilicorr",
        "top-level vllm.compilation.backends import",
    ),
)


# ===========================================================================
# exp3c: Zero-weight CPU contract scan (Mac & Colab CPU runnable)
# ===========================================================================


def _scan_import_cuda_side_effects(model_dirs: list[str]) -> dict[str, Any]:
    """Import top-level modules under `vllm/models/<dir>` and verify none trigger
    CUDA initialization or raise unexpected non-CUDA-optional errors on CPU."""
    import torch

    cuda_init_called = False
    orig_init = getattr(torch.cuda, "_lazy_init", None)

    def _trap_cuda_init(*args, **kwargs):
        nonlocal cuda_init_called
        cuda_init_called = True
        if orig_init is not None:
            return orig_init(*args, **kwargs)
        return None

    if orig_init is not None:
        torch.cuda._lazy_init = _trap_cuda_init  # type: ignore[assignment]

    imported: list[str] = []
    skipped_cuda_only: list[str] = []
    errors: list[dict[str, str]] = []

    def _is_optional_env_import_error(exc: BaseException) -> bool:
        msg = str(exc)
        if "vllm." in msg and "_C" not in msg:
            return False
        return any(
            tok in msg
            for tok in (
                "_C",
                "triton",
                "cuda",
                "flash",
                "quack",
                "cutlass",
                "helion",
                "google",
                "protobuf",
                "torchcodec",
            )
        )

    try:
        for mdir in model_dirs:
            pkg_name = f"vllm.models.{mdir}"
            cuda_init_called = False
            try:
                mod = importlib.import_module(pkg_name)
                imported.append(pkg_name)
                if cuda_init_called:
                    errors.append(
                        {
                            "module": pkg_name,
                            "kind": "cuda_init_at_import",
                            "detail": "Importing module triggered torch.cuda._lazy_init()",
                        }
                    )
                # Also import pure-Python config/registry submodules (avoid nvidia/amd kernel dirs)
                pkg_path = getattr(mod, "__path__", None)
                if pkg_path:
                    for info in pkgutil.iter_modules(pkg_path):
                        if info.name in (
                            "nvidia",
                            "amd",
                            "ops",
                            "kernels",
                            "specialized_decode",
                        ):
                            continue
                        sub_name = f"{pkg_name}.{info.name}"
                        cuda_init_called = False
                        try:
                            importlib.import_module(sub_name)
                            imported.append(sub_name)
                            if cuda_init_called:
                                errors.append(
                                    {
                                        "module": sub_name,
                                        "kind": "cuda_init_at_import",
                                        "detail": "Importing submodule triggered torch.cuda._lazy_init()",
                                    }
                                )
                        except (ImportError, ModuleNotFoundError) as exc:
                            if _is_optional_env_import_error(exc):
                                skipped_cuda_only.append(f"{sub_name}: {exc}")
                            else:
                                errors.append(
                                    {
                                        "module": sub_name,
                                        "kind": type(exc).__name__,
                                        "detail": str(exc),
                                    }
                                )
                        except Exception as exc:
                            errors.append(
                                {
                                    "module": sub_name,
                                    "kind": type(exc).__name__,
                                    "detail": str(exc),
                                }
                            )
            except (ImportError, ModuleNotFoundError) as exc:
                if _is_optional_env_import_error(exc):
                    skipped_cuda_only.append(f"{pkg_name}: {exc}")
                else:
                    errors.append(
                        {
                            "module": pkg_name,
                            "kind": type(exc).__name__,
                            "detail": str(exc),
                        }
                    )
            except Exception as exc:
                errors.append(
                    {
                        "module": pkg_name,
                        "kind": type(exc).__name__,
                        "detail": str(exc),
                    }
                )
    finally:
        if orig_init is not None:
            torch.cuda._lazy_init = orig_init  # type: ignore[assignment]

    return {
        "imported_count": len(imported),
        "skipped_cuda_only_count": len(skipped_cuda_only),
        "errors": errors,
    }


def _scan_meta_device_construction() -> dict[str, Any]:
    """Construct L0 micro models and recent PreTrainedConfig classes on meta device."""
    import torch

    built: list[dict[str, Any]] = []
    meta_ok: list[str] = []
    meta_errors: list[dict[str, str]] = []

    # 1. Verify all L0 micro model generators produce valid config + tokenizer + safetensors
    with tempfile.TemporaryDirectory(prefix="vllm_r2_l0_smoke_") as td:
        root = Path(td)
        for name in list_l0_models():
            info = build_l0_micro_model(name, root, write_weights=True)
            built.append(info)
            assert (Path(info["path"]) / "config.json").exists()
            assert (Path(info["path"]) / "tokenizer.json").exists()
            assert (Path(info["path"]) / "model.safetensors").exists()

    # 2. Verify recent vllm/models/* custom PreTrainedConfig classes instantiate cleanly
    custom_configs = [
        ("vllm.models.inkling2.configs", "Inkling2ModelConfig"),
        ("vllm.models.ergo.configs", "ErgoConfig"),
    ]
    for mod_name, cls_name in custom_configs:
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
            with torch.device("meta"):
                cfg = cls()
            assert cfg is not None
            meta_ok.append(f"{mod_name}.{cls_name}")
        except (ImportError, ModuleNotFoundError) as exc:
            if "_C" in str(exc) or "triton" in str(exc):
                continue
            meta_errors.append({"target": f"{mod_name}.{cls_name}", "error": str(exc)})
        except Exception as exc:
            meta_errors.append({"target": f"{mod_name}.{cls_name}", "error": str(exc)})

    return {
        "l0_built": built,
        "meta_ok": meta_ok,
        "meta_errors": meta_errors,
    }


def _scan_registry_cuda_init_targets() -> dict[str, Any]:
    """Check the 7 non-#74655 ModelRegistry architectures for import-time CUDA init.

    - On CUDA hosts: spawns a clean subprocess per target that traps
      `torch.cuda._lazy_init` and imports the registered model class via
      `ModelRegistry.resolve_model_cls`.
    - On CPU-only hosts (e.g. macOS): inspects the target module's AST for
      unconditional top-level `flashinfer` or `vllm.compilation.backends` imports
      that trigger CUDA init on CUDA hosts.
    """
    import ast
    import subprocess
    import torch

    cuda_avail = torch.cuda.is_available()
    results: list[dict[str, Any]] = []

    if cuda_avail:
        for arch, mod_hint, cause in NON_74655_CUDA_INIT_TARGETS:
            code = (
                "import json, torch; "
                "called = False; orig = torch.cuda._lazy_init; "
                "def _trap(*a, **kw):\n"
                "  global called; called = True; return orig(*a, **kw)\n"
                "torch.cuda._lazy_init = _trap; "
                "from vllm.model_executor.models.registry import ModelRegistry; "
                f"cls, _ = ModelRegistry.resolve_model_cls({arch!r}); "
                "print(json.dumps({'arch': "
                f"{arch!r}, 'cuda_init': called, 'cls': str(cls)}}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                info["cause"] = cause
                info["module_hint"] = mod_hint
                results.append(info)
            else:
                results.append(
                    {
                        "arch": arch,
                        "cuda_init": None,
                        "module_hint": mod_hint,
                        "cause": cause,
                        "error": (proc.stderr or proc.stdout).strip()[-400:],
                    }
                )
    else:
        repo_root = Path(__file__).resolve().parents[3]
        for arch, mod_hint, cause in NON_74655_CUDA_INIT_TARGETS:
            rel_path = Path(*mod_hint.split(".")).with_suffix(".py")
            fpath = repo_root / rel_path
            top_imports: list[str] = []
            if fpath.exists():
                tree = ast.parse(fpath.read_text(encoding="utf-8"))
                for node in tree.body:
                    stmts = [node]
                    if isinstance(node, ast.Try):
                        stmts = list(node.body)
                    for st in stmts:
                        if isinstance(st, ast.ImportFrom) and st.module:
                            if st.module.startswith(
                                ("flashinfer", "vllm.compilation.backends")
                            ):
                                top_imports.append(
                                    f"L{st.lineno}: from {st.module} import ..."
                                )
                        elif isinstance(st, ast.Import):
                            for alias in st.names:
                                if alias.name.startswith(
                                    ("flashinfer", "vllm.compilation.backends")
                                ):
                                    top_imports.append(
                                        f"L{st.lineno}: import {alias.name}"
                                    )
            results.append(
                {
                    "arch": arch,
                    "cuda_init_static": bool(top_imports),
                    "module_hint": mod_hint,
                    "top_imports": top_imports,
                    "cause": cause,
                }
            )

    return {
        "mode": "cuda_runtime" if cuda_avail else "cpu_static_ast",
        "targets_checked": len(results),
        "hits": [
            r for r in results if r.get("cuda_init") or r.get("cuda_init_static")
        ],
        "details": results,
    }


def run_exp3c() -> dict[str, Any]:
    model_dirs = [p["name"] for p in FLAGSHIP_MODEL_PROBES]
    imp_res = _scan_import_cuda_side_effects(model_dirs)
    meta_res = _scan_meta_device_construction()
    reg_res = _scan_registry_cuda_init_targets()
    if imp_res["errors"] or meta_res["meta_errors"]:
        raise AssertionError(
            f"exp3c contract scan found errors: "
            f"import_errors={imp_res['errors']}, meta_errors={meta_res['meta_errors']}, "
            f"non_74655_registry_hits={len(reg_res['hits'])}"
        )
    return {
        "suite": "exp3c",
        "import_scan": imp_res,
        "meta_scan": meta_res,
        "registry_cuda_init_scan": reg_res,
        "status": "passed",
    }


# ===========================================================================
# exp3a: SM80 / SM89 GPU probe with L0 micro weights + FP8/CUDAGraph/Backend
# ===========================================================================


def run_exp3a_gpu_probe(
    *,
    model_ref: str,
    kv_cache_dtype: str = "auto",
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
    attn_backend: str | None = None,
) -> dict[str, Any]:
    """Run one SM80/SM89 probe: eager vs CUDAGraph + BF16 vs FP8 KV + M1 sync check."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("exp3a requires CUDA GPU")

    major, minor = torch.cuda.get_device_capability(0)
    sm = f"sm{major}{minor}"

    if attn_backend:
        os.environ["VLLM_ATTENTION_BACKEND"] = attn_backend

    from vllm import LLM, SamplingParams
    from vllm.config import CompilationConfig

    with tempfile.TemporaryDirectory(prefix="vllm_r2_exp3a_") as td:
        if model_ref.startswith("l0:"):
            built = build_l0_micro_model(model_ref.split(":", 1)[1], Path(td))
            model_path = built["path"]
        else:
            model_path = model_ref

        params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)
        prompts = [
            "Explain quantum entanglement in one sentence:",
            "Write a short haiku about GPUs:",
        ]

        # Eager BF16 reference (M3 / M5 baseline)
        llm_ref = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=512,
            gpu_memory_utilization=0.65,
            enforce_eager=True,
            kv_cache_dtype="auto",
        )
        ref_outs = llm_ref.generate(prompts, params, use_tqdm=False)
        del llm_ref
        torch.cuda.empty_cache()

        # Target config under test (CUDAGraph + requested kv_cache_dtype)
        llm_tgt = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=512,
            gpu_memory_utilization=0.65,
            enforce_eager=False,
            kv_cache_dtype=kv_cache_dtype,
            compilation_config=CompilationConfig(cudagraph_mode=cudagraph_mode),
        )
        try:
            tgt_outs = llm_tgt.generate(prompts, params, use_tqdm=False)
            for idx, (r_o, t_o) in enumerate(zip(ref_outs, tgt_outs)):
                div = compare_greedy_outputs(
                    r_o,
                    t_o,
                    params=params,
                    logprob_atol=0.35 if kv_cache_dtype != "auto" else 0.25,
                    greedy_atol=0.35 if kv_cache_dtype != "auto" else 0.25,
                    context=f"exp3a:{sm}:{model_ref}:kv={kv_cache_dtype}:cg={cudagraph_mode}:p{idx}",
                )
                if not div.ok:
                    raise AssertionError(div.reason)
        finally:
            del llm_tgt
            torch.cuda.empty_cache()

    return {
        "suite": "exp3a",
        "sm": sm,
        "model": model_ref,
        "kv_cache_dtype": kv_cache_dtype,
        "cudagraph_mode": cudagraph_mode,
        "attn_backend": attn_backend,
        "status": "passed",
    }


def build_exp3_gpu_plan(profile: str) -> list[dict[str, Any]]:
    """Return isolated subprocess case specs for Exp 3A, 3B, 3C on A100 / L4."""
    mod = "hunt.r2.layer3_suites.exp3_arch_blindspot"
    cases: list[dict[str, Any]] = [
        {
            "case_id": "exp3c_cpu_contract_scan",
            "suite": "exp3_arch_blindspot",
            "command": python_module_cmd(mod, "--mode", "exp3c"),
            "timeout_s": 120,
            "env": {},
        }
    ]

    # Exp 3A: SM80/SM89 model + FP8 KV + CUDAGraph + cross-backend probes
    probe_matrix = [
        ("l0:llama4_micro", "auto", "FULL_AND_PIECEWISE", None),
        ("l0:gemma3_micro", "auto", "FULL_AND_PIECEWISE", None),
        ("l0:qwen3_moe_micro", "fp8", "FULL_AND_PIECEWISE", None),
        ("l0:hybrid_mamba_micro", "auto", "PIECEWISE", None),
        ("Qwen/Qwen3-4B-FP8", "auto", "FULL_AND_PIECEWISE", None),
        ("Qwen/Qwen3-4B-FP8", "fp8", "FULL_AND_PIECEWISE", "TRITON_ATTN"),
        ("Qwen/Qwen3.5-0.8B", "auto", "FULL_AND_PIECEWISE", None),
        ("google/gemma-4-E2B-it", "auto", "FULL_AND_PIECEWISE", None),
    ]
    if profile == "a100":
        probe_matrix.append(
            ("deepseek-ai/DeepSeek-V2-Lite-Chat", "auto", "FULL_AND_PIECEWISE", None)
        )

    for model_ref, kv_dt, cg_mode, backend in probe_matrix:
        safe_m = model_ref.replace("/", "_").replace(":", "_")
        b_tag = backend or "default"
        cid = f"exp3a_{safe_m}_kv-{kv_dt}_{cg_mode}_{b_tag}"
        cmd = python_module_cmd(
            mod,
            "--mode",
            "exp3a",
            "--model",
            model_ref,
            "--kv-cache-dtype",
            kv_dt,
            "--cudagraph-mode",
            cg_mode,
        )
        if backend:
            cmd.extend(["--attn-backend", backend])
        cases.append(
            {
                "case_id": cid,
                "suite": "exp3_arch_blindspot",
                "command": cmd,
                "timeout_s": 300,
                "env": sync_check_env("error"),
                "meta": {
                    "model": model_ref,
                    "kv_cache_dtype": kv_dt,
                    "cudagraph_mode": cg_mode,
                    "attn_backend": backend,
                },
            }
        )

    # Exp 3B: Curated cross-architecture upstream pytest sweep (isolated per target)
    for tgt in CURATED_PYTEST_TARGETS:
        cases.append(
            {
                "case_id": f"exp3b_pytest_{tgt['id']}",
                "suite": "exp3_arch_blindspot",
                "command": [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "-x",
                    tgt["path"],
                ],
                "timeout_s": tgt["timeout_s"],
                "env": {},
                "meta": {"pytest_target": tgt["path"]},
            }
        )

    return cases


def build_exp3b_l4_plan() -> list[dict[str, Any]]:
    """Targeted Wave 1.5 L4 plan: exp3b cross-arch pytest + fixed hybrid_mamba_micro + exp3c."""
    mod = "hunt.r2.layer3_suites.exp3_arch_blindspot"
    cases: list[dict[str, Any]] = [
        {
            "case_id": "exp3c_cpu_contract_scan",
            "suite": "exp3_arch_blindspot",
            "command": python_module_cmd(mod, "--mode", "exp3c"),
            "timeout_s": 180,
            "env": {},
        },
        {
            "case_id": "exp3a_l0_hybrid_mamba_micro_kv-auto_PIECEWISE_default",
            "suite": "exp3_arch_blindspot",
            "command": python_module_cmd(
                mod,
                "--mode",
                "exp3a",
                "--model",
                "l0:hybrid_mamba_micro",
                "--kv-cache-dtype",
                "auto",
                "--cudagraph-mode",
                "PIECEWISE",
            ),
            "timeout_s": 300,
            "env": sync_check_env("error"),
            "meta": {"model": "l0:hybrid_mamba_micro", "cudagraph_mode": "PIECEWISE"},
        },
    ]
    for tgt in CURATED_PYTEST_TARGETS:
        cases.append(
            {
                "case_id": f"exp3b_pytest_{tgt['id']}",
                "suite": "exp3_arch_blindspot",
                "command": [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "-x",
                    tgt["path"],
                ],
                "timeout_s": tgt["timeout_s"],
                "env": {},
                "meta": {"pytest_target": tgt["path"]},
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 3: SM80/SM89 blindspot & CPU scan"
    )
    parser.add_argument("--mode", choices=["exp3a", "exp3c"], required=True)
    parser.add_argument("--model", type=str, default="l0:llama4_micro")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto")
    parser.add_argument("--cudagraph-mode", type=str, default="FULL_AND_PIECEWISE")
    parser.add_argument("--attn-backend", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "exp3c":
        res = run_exp3c()
    else:
        res = run_exp3a_gpu_probe(
            model_ref=args.model,
            kv_cache_dtype=args.kv_cache_dtype,
            cudagraph_mode=args.cudagraph_mode,
            attn_backend=args.attn_backend,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
