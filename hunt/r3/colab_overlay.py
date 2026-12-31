#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-compile `.so` overlay for running latest `origin/main` Python on Colab.

Precompiled nightly wheels (`wheels.vllm.ai/nightly`) lag `origin/main` by days.
This script overlays `.py` files from a local git checkout (`--repo-dir`) onto
the installed `vllm` package in `site-packages`, while preserving all compiled
`.so` extensions and `_version.py` from the wheel.

Usage (on Colab after `pip install --pre vllm`):
    python hunt/r3/colab_overlay.py --repo-dir /content/vllm-r3
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def overlay_vllm_python(repo_dir: Path, dry_run: bool = False) -> dict[str, int]:
    """Copy `.py` files from `repo_dir/vllm` onto installed site-packages `vllm`."""
    import vllm

    src_root = repo_dir.resolve() / "vllm"
    dst_root = Path(vllm.__file__).resolve().parent

    if not src_root.is_dir():
        raise FileNotFoundError(f"Source vllm/ not found at {src_root}")
    if src_root == dst_root:
        return {"copied": 0, "skipped": 0}

    copied = 0
    skipped = 0
    for src_py in src_root.rglob("*.py"):
        rel = src_py.relative_to(src_root)
        # Preserve wheel's generated _version.py so version metadata stays intact.
        if rel.as_posix() == "_version.py":
            skipped += 1
            continue
        dst_py = dst_root / rel
        if not dry_run:
            dst_py.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_py, dst_py)
        copied += 1

    return {"copied": copied, "skipped": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Overlay latest vLLM .py files onto precompiled wheel .so install."
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path.cwd(),
        help="Path to vLLM git checkout containing vllm/",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stats = overlay_vllm_python(args.repo_dir, dry_run=args.dry_run)
    mode = "DRY-RUN" if args.dry_run else "OVERLAY"
    print(
        f"[{mode}] Overlaid {stats['copied']} .py files "
        f"(preserved {stats['skipped']} generated file(s), kept wheel .so binaries)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
