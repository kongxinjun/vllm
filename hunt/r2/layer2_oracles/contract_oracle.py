# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract oracle encoding invariants from kv_offload/{ARCHITECTURE,CODE_PRINCIPLES}.md
and ec_transfer/ec_connector/{tiering,cpu}.
"""

from __future__ import annotations

from typing import Any


def assert_cpu_offloading_manager_invariants(manager: Any) -> None:
    """Verify CPUOffloadingManager chunk pool conservation & refcount invariants.

    Contracts (CODE_PRINCIPLES.md / ARCHITECTURE.md):
    1. Every chunk_id in [0, num_chunks) appears in exactly one place:
       free_list, policy live entries, or deferred_release_chunk_ids.
    2. No duplicate chunk_ids anywhere.
    3. Every live chunk has ref_cnt >= -1 (write-pending=-1, evictable=0, pinned>0).
    4. Write-pending count matches actual unready entries + deferred releases.
    """
    free_list = list(manager._free_list)
    assert len(free_list) == len(set(free_list)), (
        f"Duplicate chunk_ids in _free_list: {free_list}"
    )

    policy = manager._policy
    live_ids: list[int] = []
    unready_count = 0
    for key, chunk in policy._entries.items() if hasattr(policy, "_entries") else []:
        assert chunk.ref_cnt >= -1, f"Invalid ref_cnt={chunk.ref_cnt} for key={key!r}"
        live_ids.append(chunk.chunk_id)
        if not chunk.is_ready:
            unready_count += 1

    deferred_ids = set(getattr(manager, "_deferred_release_chunk_ids", ()))
    free_set = set(free_list)
    live_set = set(live_ids)

    assert len(live_ids) == len(live_set), "Duplicate chunk_ids in policy entries"
    assert not (free_set & live_set), (
        f"Chunk ids simultaneously free and live: {free_set & live_set}"
    )
    assert not (free_set & deferred_ids), (
        f"Chunk ids simultaneously free and deferred: {free_set & deferred_ids}"
    )
    assert not (live_set & deferred_ids), (
        f"Chunk ids simultaneously live and deferred: {live_set & deferred_ids}"
    )

    total_accounted = len(free_set) + len(live_set) + len(deferred_ids)
    expected_total = manager._num_chunks
    if hasattr(policy, "_entries"):
        assert total_accounted == expected_total, (
            f"Chunk pool leak/duplication: free={len(free_set)}, live={len(live_set)}, "
            f"deferred={len(deferred_ids)}, total={total_accounted} != {expected_total}"
        )

    expected_wp = unready_count + len(deferred_ids)
    if hasattr(policy, "_entries") and hasattr(manager, "_num_write_pending_chunks"):
        assert manager._num_write_pending_chunks == expected_wp, (
            f"_num_write_pending_chunks={manager._num_write_pending_chunks} "
            f"!= unready({unready_count}) + deferred({len(deferred_ids)})"
        )


def assert_ec_embedding_cache_invariants(cache: Any) -> None:
    """Verify EmbeddingCache block conservation, pin/evictable accounting, and stale rules."""
    with cache._lock:
        free_blocks = list(cache._free_blocks)
        assert len(free_blocks) == len(set(free_blocks)), (
            f"Duplicate block IDs in _free_blocks: {free_blocks}"
        )
        free_set = set(free_blocks)
        used_set: set[int] = set()
        evictable_blocks = 0
        unready_count = 0

        for key, entry in cache._entries.items():
            for bid in entry.block_ids:
                assert 0 <= bid < cache._num_blocks, f"Out-of-range block id {bid}"
                assert bid not in free_set, (
                    f"Block {bid} for key {key!r} is also in _free_blocks"
                )
                assert bid not in used_set, (
                    f"Block {bid} double-allocated across entries (key={key!r})"
                )
                used_set.add(bid)

            if entry.stale:
                assert not entry.ready, (
                    f"Stale entry {key!r} must never report ready=True"
                )
                assert key not in cache._entries_free_list, (
                    f"Stale entry {key!r} must not be in _entries_free_list"
                )
            if entry._pin_count == -1:
                unready_count += 1
            elif entry._pin_count == 0 and not entry.stale:
                evictable_blocks += len(entry.block_ids)
                assert key in cache._entries_free_list, (
                    f"Evictable entry {key!r} missing from _entries_free_list"
                )
            elif entry._pin_count > 0:
                assert key not in cache._entries_free_list, (
                    f"Pinned entry {key!r} must not be in _entries_free_list"
                )
            else:
                assert entry._pin_count >= -1, (
                    f"Negative pin_count={entry._pin_count} for {key!r}"
                )

        assert len(free_set) + len(used_set) == cache._num_blocks, (
            f"EC EmbeddingCache block conservation violated: "
            f"free={len(free_set)} + used={len(used_set)} != {cache._num_blocks}"
        )
        assert cache._evictable_block_count == evictable_blocks, (
            f"_evictable_block_count={cache._evictable_block_count} != actual {evictable_blocks}"
        )
        assert cache._num_unready == unready_count, (
            f"_num_unready={cache._num_unready} != actual {unready_count}"
        )
        assert cache._reserved_missing_blocks >= 0, (
            f"_reserved_missing_blocks went negative: {cache._reserved_missing_blocks}"
        )


def assert_ec_fs_capacity_invariants(fs_manager: Any) -> None:
    """Verify ECFileSystemTierManager capacity accounting matches indexed entries."""
    indexed_bytes = sum(e.file_size_bytes for e in fs_manager._entries.values())
    assert fs_manager._used_bytes == indexed_bytes, (
        f"EC FS _used_bytes={fs_manager._used_bytes} != sum(_entries)={indexed_bytes}"
    )
    assert fs_manager._reserved_write_bytes >= 0, (
        f"EC FS _reserved_write_bytes negative: {fs_manager._reserved_write_bytes}"
    )
    assert fs_manager._pending_delete_bytes >= 0, (
        f"EC FS _pending_delete_bytes negative: {fs_manager._pending_delete_bytes}"
    )
    assert (
        fs_manager._used_bytes <= fs_manager._capacity_bytes
        or len(fs_manager._entries) <= 1
    ), (
        f"EC FS _used_bytes={fs_manager._used_bytes} exceeded capacity={fs_manager._capacity_bytes}"
    )
