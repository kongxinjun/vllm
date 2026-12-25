# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Colab GPU engineering bootstrap for vLLM Round 2 Wave 1.

Responsibilities:
1. Probe hardware & system (nvidia-smi, SM compute capability, VRAM GB,
   /content and /dev/shm free space, CUDA / Torch / Triton versions).
2. Perform reliable two-stage editable installation of the checked-out vLLM
   source tree WITHOUT raw PYTHONPATH overrides (which miss 15+ .so extensions
   and fail `import vllm._C`):
   - Stage 1: `VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=nightly
     uv pip install --no-build-isolation --no-deps -e <repo>`
   - Stage 2 (fallback if nightly wheel commit mismatches or fails):
     install nightly wheel (`vllm --pre --extra-index-url https://wheels.vllm.ai/nightly`)
     if not already present, symlink all precompiled `.so`, `vllm-rs`,
     `_version.py`, and `libs` from `site-packages/vllm/` into `<repo>/vllm/`,
     then run editable install with `VLLM_TARGET_DEVICE=empty` (skipping CMake
     recompilation) so `vllm` resolves directly to `<repo>/vllm`.
3. Verify `import vllm, vllm._C` succeeds and `vllm.__file__` points inside
   `<repo>/vllm`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import site
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

NIGHTLY_INDEX_URL = "https://wheels.vllm.ai/nightly"
BUILD_DEPS = [
    "setuptools-rust",
    "setuptools-scm",
    "packaging",
]
LIGHTWEIGHT_DEPS = [
    "hypothesis",
    "pytest",
    "psutil",
    "safetensors",
    "pillow",
    "requests",
]


def _disk_free_gb(path: str) -> float | None:
    try:
        usage = shutil.disk_usage(path)
        return round(usage.free / (1024**3), 2)
    except OSError:
        return None


def probe_system() -> dict[str, Any]:
    """Collect hardware, disk, GPU SM/VRAM, CUDA, Torch, and Triton metadata."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "disk_free_gb": {
            "content": _disk_free_gb("/content"),
            "dev_shm": _disk_free_gb("/dev/shm"),
            "cwd": _disk_free_gb(os.getcwd()),
            "tmp": _disk_free_gb("/tmp"),
        },
        "gpu": None,
        "torch": None,
        "triton": None,
    }

    # nvidia-smi probe
    if shutil.which("nvidia-smi"):
        try:
            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            ).strip()
            gpus = []
            for line in smi.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    gpus.append(
                        {
                            "name": parts[0],
                            "vram_total_gb": round(float(parts[1]) / 1024.0, 2),
                            "vram_free_gb": round(float(parts[2]) / 1024.0, 2),
                            "driver": parts[3],
                            "compute_cap": parts[4],
                        }
                    )
            info["gpu"] = gpus
        except Exception as exc:
            info["nvidia_smi_error"] = str(exc)

    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        sm = None
        device_name = None
        vram_gb = None
        if cuda_avail:
            major, minor = torch.cuda.get_device_capability(0)
            sm = f"sm{major}{minor}"
            device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
        info["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": cuda_avail,
            "device_count": torch.cuda.device_count() if cuda_avail else 0,
            "device_name": device_name,
            "sm": sm,
            "vram_gb": vram_gb,
        }
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import triton

        info["triton"] = getattr(triton, "__version__", "installed")
    except Exception:
        info["triton"] = None

    return info


def _pip_cmd_prefix() -> list[str]:
    """Return `uv pip` (with --system if outside venv) or `python -m pip`."""
    uv = shutil.which("uv")
    in_venv = sys.prefix != sys.base_prefix
    if uv:
        cmd = [uv, "pip"]
        return cmd
    return [sys.executable, "-m", "pip"]


def _pip_install(
    args: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    prefix = _pip_cmd_prefix()
    full_cmd = [*prefix, "install"]
    if prefix[0].endswith("uv") and sys.prefix == sys.base_prefix:
        full_cmd.append("--system")
    full_cmd.extend(args)
    print(f"[bootstrap] running: {' '.join(full_cmd)}", flush=True)
    return subprocess.run(
        full_cmd,
        env=env,
        text=True,
        check=False,
    )


def _find_site_packages_vllm(repo_dir: Path) -> Path | None:
    """Locate an installed non-editable site-packages/vllm directory."""
    candidates: list[Path] = []
    for sp in site.getsitepackages():
        candidates.append(Path(sp) / "vllm")
    user_sp = site.getusersitepackages()
    if user_sp:
        candidates.append(Path(user_sp) / "vllm")

    repo_vllm = (repo_dir / "vllm").resolve()
    for cand in candidates:
        if cand.is_dir() and cand.resolve() != repo_vllm:
            if any(cand.glob("*.so")) or (cand / "_C.abi3.so").exists():
                return cand
    return None


def _symlink_precompiled_artifacts(src_vllm: Path, dst_vllm: Path) -> list[str]:
    """Symlink precompiled .so, vllm-rs, _version.py, and libs into dst_vllm."""
    linked: list[str] = []
    patterns = ["*.so", "*.pyd", "vllm-rs", "_version.py"]

    for pat in patterns:
        for src_item in src_vllm.glob(pat):
            dst_item = dst_vllm / src_item.name
            if dst_item.is_symlink() or dst_item.exists():
                if dst_item.is_dir() and not dst_item.is_symlink():
                    continue
                dst_item.unlink()
            dst_item.symlink_to(src_item.resolve())
            linked.append(src_item.name)

    # Also walk nested subpackages (e.g., vllm/v1/kv_offload/... or vllm/libs/)
    for sub_so in src_vllm.rglob("*.so"):
        rel = sub_so.relative_to(src_vllm)
        if len(rel.parts) == 1:
            continue
        dst_sub = dst_vllm / rel
        dst_sub.parent.mkdir(parents=True, exist_ok=True)
        if dst_sub.is_symlink() or dst_sub.exists():
            dst_sub.unlink()
        dst_sub.symlink_to(sub_so.resolve())
        linked.append(str(rel))

    libs_dir = src_vllm / "libs"
    dst_libs = dst_vllm / "libs"
    if libs_dir.is_dir() and not dst_libs.exists():
        dst_libs.symlink_to(libs_dir.resolve())
        linked.append("libs/")

    return sorted(set(linked))


def _verify_vllm_import(repo_dir: Path) -> dict[str, Any]:
    """Verify in a fresh subprocess that `import vllm, vllm._C` works and
    resolves inside `repo_dir / 'vllm'`."""
    expected_prefix = str((repo_dir / "vllm").resolve())
    code = (
        "import json, pathlib, vllm, vllm._C; "
        "p = str(pathlib.Path(vllm.__file__).resolve()); "
        "c = str(pathlib.Path(vllm._C.__file__).resolve()); "
        "print(json.dumps({'vllm_file': p, 'vllm_C': c, 'version': getattr(vllm, '__version__', 'unknown')}))"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"vLLM import verification failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    if not data["vllm_file"].startswith(expected_prefix):
        raise RuntimeError(
            f"vllm.__file__={data['vllm_file']!r} does not point into {expected_prefix!r}"
        )
    return data


def install_vllm_editable(
    repo_dir: Path,
    install_deps: bool = True,
    hf_home: str | None = None,
) -> dict[str, Any]:
    """Perform two-stage precompiled editable installation of vLLM."""
    repo_dir = repo_dir.resolve()
    if not (repo_dir / "setup.py").exists() or not (repo_dir / "vllm").is_dir():
        raise FileNotFoundError(f"Not a valid vLLM repo directory: {repo_dir}")

    if hf_home:
        os.environ["HF_HOME"] = hf_home
        Path(hf_home).mkdir(parents=True, exist_ok=True)

    # Ensure uv is available for fast installs on Colab
    if not shutil.which("uv"):
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "uv"],
            check=False,
        )

    if install_deps:
        _pip_install(["-q", *BUILD_DEPS, *LIGHTWEIGHT_DEPS])
    else:
        _pip_install(["-q", *BUILD_DEPS])

    # Stage 1: Native setup.py precompiled wheel extraction
    env_stage1 = os.environ.copy()
    env_stage1["VLLM_USE_PRECOMPILED"] = "1"
    env_stage1["VLLM_PRECOMPILED_WHEEL_COMMIT"] = "nightly"
    env_stage1.pop("PYTHONPATH", None)

    print(
        "[bootstrap] Stage 1: trying VLLM_USE_PRECOMPILED=1 nightly editable install...",
        flush=True,
    )
    res1 = _pip_install(
        ["--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
        env=env_stage1,
    )
    if res1.returncode == 0:
        try:
            ver = _verify_vllm_import(repo_dir)
            return {"stage": "stage1_precompiled_editable", "verified": ver}
        except Exception as exc:
            print(
                f"[bootstrap] Stage 1 import check failed, falling back to Stage 2: {exc}",
                flush=True,
            )

    # Stage 2: Ensure nightly wheel is installed in site-packages, copy/symlink
    # precompiled artifacts into repo_dir/vllm/, then register editable install.
    print(
        "[bootstrap] Stage 2: fallback via nightly wheel + precompiled artifact symlinks...",
        flush=True,
    )
    src_vllm = _find_site_packages_vllm(repo_dir)
    if src_vllm is None:
        res_wheel = _pip_install(
            ["--pre", "--extra-index-url", NIGHTLY_INDEX_URL, "vllm"]
        )
        if res_wheel.returncode != 0:
            raise RuntimeError(
                f"Stage 2 failed to install nightly vllm wheel (rc={res_wheel.returncode})"
            )
        src_vllm = _find_site_packages_vllm(repo_dir)
    if src_vllm is None:
        raise RuntimeError("Stage 2 could not locate precompiled site-packages/vllm")

    # Copy artifacts to a persistent staging dir before editable install replaces site-packages/vllm
    staging_dir = Path("/tmp/vllm_precompiled_artifacts")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for pat in ("*.so", "vllm-rs", "_version.py"):
        for item in src_vllm.glob(pat):
            shutil.copy2(item, staging_dir / item.name)
            copied += 1
    for sub_so in src_vllm.rglob("*.so"):
        rel = sub_so.relative_to(src_vllm)
        if len(rel.parts) > 1:
            dst = staging_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sub_so, dst)
            copied += 1
    if (src_vllm / "libs").is_dir():
        shutil.copytree(src_vllm / "libs", staging_dir / "libs")

    linked = _symlink_precompiled_artifacts(staging_dir, repo_dir / "vllm")
    print(
        f"[bootstrap] Linked {len(linked)} precompiled artifacts ({copied} copied) into {repo_dir / 'vllm'}",
        flush=True,
    )

    env_stage2 = os.environ.copy()
    env_stage2["VLLM_TARGET_DEVICE"] = "empty"
    env_stage2["VLLM_USE_PRECOMPILED"] = "0"
    env_stage2.pop("PYTHONPATH", None)
    res2 = _pip_install(
        ["--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
        env=env_stage2,
    )
    if res2.returncode == 0:
        try:
            ver = _verify_vllm_import(repo_dir)
            return {
                "stage": "stage2_nightly_symlink_editable",
                "linked_artifacts_count": len(linked),
                "verified": ver,
            }
        except Exception as exc:
            print(
                f"[bootstrap] Stage 2 editable verify failed, writing purelib .pth fallback: {exc}",
                flush=True,
            )
    else:
        print(
            f"[bootstrap] Stage 2 editable install returned rc={res2.returncode}, "
            "writing purelib 00_vllm_fork.pth fallback...",
            flush=True,
        )

    purelib = Path(sysconfig.get_paths()["purelib"])
    pth_file = purelib / "00_vllm_fork.pth"
    pth_file.write_text(
        f"import sys; sys.path.insert(0, {str(repo_dir)!r})\n",
        encoding="utf-8",
    )
    print(f"[bootstrap] Wrote {pth_file}", flush=True)
    ver = _verify_vllm_import(repo_dir)
    return {
        "stage": "stage2_nightly_symlink_pth",
        "linked_artifacts_count": len(linked),
        "pth_file": str(pth_file),
        "verified": ver,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU bootstrap for vLLM R2")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/vllm"))
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--skip-deps", action="store_true")
    parser.add_argument("--hf-home", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    probe = probe_system()
    result: dict[str, Any] = {"probe": probe}
    if not args.probe_only:
        result["install"] = install_vllm_editable(
            args.repo_dir,
            install_deps=not args.skip_deps,
            hf_home=args.hf_home,
        )

    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
