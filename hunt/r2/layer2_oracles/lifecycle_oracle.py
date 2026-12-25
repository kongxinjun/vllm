# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M6 Resource conservation, bounded reset, and VRAM leak-slope oracle."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import dataclass


def assert_block_conservation(
    *,
    init_free_blocks: int,
    final_free_blocks: int,
    in_flight_transfers: int = 0,
    context: str = "drain",
) -> None:
    """Assert 100% of KV/EC blocks are returned and no transfers remain in flight."""
    if in_flight_transfers != 0:
        raise AssertionError(
            f"[{context}] in-flight transfers leaked: {in_flight_transfers} != 0"
        )
    if final_free_blocks != init_free_blocks:
        raise AssertionError(
            f"[{context}] block leak detected: final_free_blocks={final_free_blocks} "
            f"!= init_free_blocks={init_free_blocks} "
            f"(delta={final_free_blocks - init_free_blocks})"
        )


def assert_bounded_reset(
    reset_fn: Callable[[], bool],
    *,
    max_attempts: int = 50,
    sleep_s: float = 0.05,
    timeout_s: float = 15.0,
    label: str = "reset_cache",
) -> int:
    """Assert `reset_prefix_cache()` / `reset_mm_cache()` returns True within bounds."""
    deadline = time.monotonic() + timeout_s
    for attempt in range(1, max_attempts + 1):
        if reset_fn():
            return attempt
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"[{label}] did not converge within {timeout_s:.1f}s ({attempt} attempts)"
            )
        time.sleep(sleep_s)
    raise AssertionError(f"[{label}] returned False for all {max_attempts} attempts")


@dataclass(frozen=True)
class VramSlopeReport:
    samples_bytes: list[int]
    slope_bytes_per_round: float
    r_squared: float
    net_growth_bytes: int
    leaked: bool
    reason: str = ""


class VramLeakSlopeMonitor:
    """Detect GPU tensor view / cache leaks across N eviction rounds.

    Computes ordinary least squares regression slope of `torch.cuda.memory_allocated()`
    (after warmup skip + `gc.collect()` + `torch.cuda.synchronize()`).
    Catches bugs like #75950 where evicted GPU tensors stay referenced.
    """

    def __init__(
        self,
        *,
        warmup_rounds: int = 3,
        slope_threshold_bytes: float = 512 * 1024,  # 512 KiB/round
        min_r_squared: float = 0.70,
    ) -> None:
        self.warmup_rounds = warmup_rounds
        self.slope_threshold_bytes = slope_threshold_bytes
        self.min_r_squared = min_r_squared
        self._samples: list[int] = []

    def record_round(self) -> int:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = int(torch.cuda.memory_allocated())
        else:
            allocated = 0
        self._samples.append(allocated)
        return allocated

    def record_manual(self, allocated_bytes: int) -> None:
        """Allow deterministic unit testing without CUDA."""
        self._samples.append(int(allocated_bytes))

    def analyze(self) -> VramSlopeReport:
        pts = self._samples[self.warmup_rounds :]
        n = len(pts)
        if n < 3:
            return VramSlopeReport(
                samples_bytes=list(self._samples),
                slope_bytes_per_round=0.0,
                r_squared=0.0,
                net_growth_bytes=pts[-1] - pts[0] if n >= 2 else 0,
                leaked=False,
                reason="insufficient post-warmup samples",
            )

        xs = list(range(n))
        mean_x = sum(xs) / n
        mean_y = sum(pts) / n
        ss_xx = sum((x - mean_x) ** 2 for x in xs)
        ss_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, pts))
        ss_yy = sum((y - mean_y) ** 2 for y in pts)

        slope = ss_xy / ss_xx if ss_xx > 0 else 0.0
        r2 = (ss_xy**2) / (ss_xx * ss_yy) if (ss_xx > 0 and ss_yy > 0) else 0.0
        net_growth = pts[-1] - pts[0]

        leaked = (
            slope > self.slope_threshold_bytes
            and r2 >= self.min_r_squared
            and net_growth > self.slope_threshold_bytes * max(1, n // 2)
        )
        reason = ""
        if leaked:
            reason = (
                f"VRAM leak detected: slope={slope / (1024**2):.2f} MiB/round, "
                f"R^2={r2:.3f}, net_growth={net_growth / (1024**2):.2f} MiB over {n} rounds"
            )
        return VramSlopeReport(
            samples_bytes=list(self._samples),
            slope_bytes_per_round=slope,
            r_squared=r2,
            net_growth_bytes=net_growth,
            leaked=leaked,
            reason=reason,
        )
