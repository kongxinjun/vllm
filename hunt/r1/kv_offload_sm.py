# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Suite 2: KV Offload Hypothesis RuleBasedStateMachine & fault-injection suite.

Drives the real vLLM KV offload managers (`CPUOffloadingManager` with LRU and ARC
policies, retention/invalidation hints, quarantine_store, reset_cache,
store_threshold, drain/partial store) and `TieringOffloadingManager` with an
in-memory fault-injectable secondary tier.
"""

from __future__ import annotations

import time
import traceback
from collections import Counter
from typing import Any

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from hunt.r1 import Finding, SuiteReport, match_open_prs


def _tb() -> str:
    return traceback.format_exc()


def _record(
    report: SuiteReport,
    target: str,
    category: str,
    summary: str,
    repro_input: Any,
    tb: str,
) -> None:
    report.cases_failed += 1
    report.findings.append(
        Finding(
            suite="kv_offload",
            target=target,
            category=category,
            summary=summary,
            repro_input=repro_input,
            traceback=tb,
            overlap_pr_hints=match_open_prs("kv_offload", target, summary),
        )
    )


def _build_cpu_offload_state_machine(
    *,
    num_chunks: int,
    cache_policy: str,
    enable_events: bool,
    store_threshold: int,
    max_tracker_size: int,
    num_keys: int = 8,
    num_reqs: int = 4,
) -> type[RuleBasedStateMachine]:
    """Create a Hypothesis RuleBasedStateMachine class for a given manager config."""
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import (
        LookupResult,
        OffloadKey,
        ReqContext,
        ScheduleEndContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
    from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
    from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

    key_pool: list[OffloadKey] = [
        make_offload_key(f"blk-{i:04d}".encode(), i % 2) for i in range(num_keys)
    ]
    req_ids = [f"req-{i}" for i in range(num_reqs)]
    lease_ids = [f"lease-{i}" for i in range(3)]
    triggers = [
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_HANDOFF,
        StoreTrigger.ON_PREEMPTION,
    ]

    class CPUOffloadStateMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.mgr = CPUOffloadingManager(
                num_chunks=num_chunks,
                cache_policy=cache_policy,
                enable_events=enable_events,
                store_threshold=store_threshold,
                max_tracker_size=max_tracker_size,
            )
            self._msg_seq = 0
            # Pending store jobs: list of (keys, positions, req_ctx, trigger)
            self.pending_stores: list[
                tuple[list[OffloadKey], list[int], ReqContext, StoreTrigger]
            ] = []
            # Pending load jobs: list of (keys, req_ctx)
            self.pending_loads: list[tuple[list[OffloadKey], ReqContext]] = []
            # Keys whose last store failed or was quarantined (must not be HIT until re-stored)
            self.failed_keys: set[OffloadKey] = set()
            # Shadow active load refcount per key
            self.active_load_refs: Counter[OffloadKey] = Counter()
            # Shadow pending store keys
            self.pending_store_keys: set[OffloadKey] = set()
            # Track active requests
            self.active_reqs: dict[str, ReqContext] = {}

        def _get_req(self, req_idx: int) -> ReqContext:
            rid = req_ids[req_idx]
            ctx = self.active_reqs.get(rid)
            if ctx is None:
                ctx = ReqContext(req_id=rid)
                self.active_reqs[rid] = ctx
                self.mgr.on_new_request(ctx)
            return ctx

        @rule(
            req_idx=st.integers(0, num_reqs - 1),
            hint_kind=st.sampled_from(
                ["none", "retain", "release", "invalidate_lease", "invalidate_req"]
            ),
            lease_idx=st.integers(0, len(lease_ids) - 1),
        )
        def new_request_with_hint(
            self, req_idx: int, hint_kind: str, lease_idx: int
        ) -> None:
            rid = req_ids[req_idx]
            lid = lease_ids[lease_idx]
            self._msg_seq += 1
            envelope = None
            if hint_kind == "retain":
                envelope = KvHintsEnvelope(
                    protocol_version="0.1",
                    message_id=f"m-{self._msg_seq}",
                    actions=[
                        KvHintAction(
                            action_id=f"a-{self._msg_seq}",
                            action_type="cpu.retain",
                            action_version="1.0",
                            payload={"lease_id": lid, "ttl_s": 60.0},
                        )
                    ],
                )
            elif hint_kind == "release":
                envelope = KvHintsEnvelope(
                    protocol_version="0.1",
                    message_id=f"m-{self._msg_seq}",
                    actions=[
                        KvHintAction(
                            action_id=f"a-{self._msg_seq}",
                            action_type="cpu.release",
                            action_version="1.0",
                            payload={"lease_id": lid},
                        )
                    ],
                )
            elif hint_kind == "invalidate_lease":
                envelope = KvHintsEnvelope(
                    protocol_version="0.1",
                    message_id=f"m-{self._msg_seq}",
                    actions=[
                        KvHintAction(
                            action_id=f"a-{self._msg_seq}",
                            action_type="cpu.invalidate",
                            action_version="1.0",
                            payload={"lease_id": lid},
                        )
                    ],
                )
            elif hint_kind == "invalidate_req":
                envelope = KvHintsEnvelope(
                    protocol_version="0.1",
                    message_id=f"m-{self._msg_seq}",
                    actions=[
                        KvHintAction(
                            action_id=f"a-{self._msg_seq}",
                            action_type="cpu.invalidate",
                            action_version="1.0",
                            payload={"scope": "request"},
                        )
                    ],
                )
            ctx = ReqContext(req_id=rid, kv_hints=envelope, session_id=lid)
            self.active_reqs[rid] = ctx
            self.mgr.on_new_request(ctx)

        @rule(
            req_idx=st.integers(0, num_reqs - 1),
            key_indices=st.lists(
                st.integers(0, num_keys - 1),
                min_size=1,
                max_size=min(4, num_keys),
                unique=True,
            ),
            trigger_idx=st.integers(0, len(triggers) - 1),
            drain=st.booleans(),
        )
        def prepare_store(
            self,
            req_idx: int,
            key_indices: list[int],
            trigger_idx: int,
            drain: bool,
        ) -> None:
            ctx = self._get_req(req_idx)
            keys = [key_pool[i] for i in key_indices]
            positions = [(i + 1) * 16 for i in range(len(keys))]
            trig = triggers[trigger_idx]
            out = self.mgr.prepare_store(
                keys, positions, ctx, trigger=trig, drain=drain
            )
            if out is None:
                return
            # Evicted keys MUST NOT be in-flight (neither pending load nor pending store)
            for ev_key in out.evicted_keys:
                assert self.active_load_refs[ev_key] == 0, (
                    f"In-flight load key {ev_key!r} was evicted!"
                )
                assert ev_key not in self.pending_store_keys, (
                    f"In-flight store key {ev_key!r} was evicted!"
                )
            if out.keys_to_store:
                pos_map = dict(zip(keys, positions))
                stored_pos = [pos_map[k] for k in out.keys_to_store]
                self.pending_stores.append(
                    (list(out.keys_to_store), stored_pos, ctx, trig)
                )
                for k in out.keys_to_store:
                    self.pending_store_keys.add(k)
                    self.failed_keys.discard(k)

        @precondition(lambda self: len(self.pending_stores) > 0)
        @rule(
            job_idx=st.integers(0, 100),
            success=st.booleans(),
        )
        def complete_store(self, job_idx: int, success: bool) -> None:
            idx = job_idx % len(self.pending_stores)
            keys, positions, ctx, trig = self.pending_stores.pop(idx)
            self.mgr.complete_store(keys, positions, ctx, trigger=trig, success=success)
            for k in keys:
                self.pending_store_keys.discard(k)
                if not success:
                    self.failed_keys.add(k)
                    # A failed store must NEVER be readable as HIT
                    res = self.mgr.lookup(k, ctx)
                    assert res is not LookupResult.HIT, (
                        f"Failed store key {k!r} returned LookupResult.HIT!"
                    )

        @precondition(lambda self: len(self.pending_stores) > 0)
        @rule(job_idx=st.integers(0, 100))
        def quarantine_store(self, job_idx: int) -> None:
            idx = job_idx % len(self.pending_stores)
            keys, _positions, ctx, _trig = self.pending_stores.pop(idx)
            self.mgr.quarantine_store(keys)
            for k in keys:
                self.pending_store_keys.discard(k)
                self.failed_keys.add(k)
                res = self.mgr.lookup(k, ctx)
                assert res is LookupResult.MISS, (
                    f"Quarantined store key {k!r} returned {res} instead of MISS!"
                )

        @rule(
            req_idx=st.integers(0, num_reqs - 1),
            key_indices=st.lists(
                st.integers(0, num_keys - 1),
                min_size=1,
                max_size=min(4, num_keys),
                unique=True,
            ),
        )
        def lookup_and_prepare_load(self, req_idx: int, key_indices: list[int]) -> None:
            ctx = self._get_req(req_idx)
            keys = [key_pool[i] for i in key_indices]
            positions = [(i + 1) * 16 for i in range(len(keys))]
            hit_keys: list[OffloadKey] = []
            hit_positions: list[int] = []
            for k, p in zip(keys, positions):
                res = self.mgr.lookup(k, ctx)
                if k in self.failed_keys:
                    assert res is not LookupResult.HIT, (
                        f"Previously failed/quarantined key {k!r} became HIT!"
                    )
                if res is LookupResult.HIT:
                    hit_keys.append(k)
                    hit_positions.append(p)
            # Also exercise commit_hits
            committed = self.mgr.commit_hits(keys, positions, ctx)
            if committed is not None and committed.readable:
                assert len(hit_keys) == len(keys)
            if hit_keys:
                spec = self.mgr.prepare_load(hit_keys, hit_positions, ctx)
                assert spec is not None
                self.pending_loads.append((hit_keys, ctx))
                for k in hit_keys:
                    self.active_load_refs[k] += 1

        @precondition(lambda self: len(self.pending_loads) > 0)
        @rule(job_idx=st.integers(0, 100))
        def complete_load(self, job_idx: int) -> None:
            idx = job_idx % len(self.pending_loads)
            keys, ctx = self.pending_loads.pop(idx)
            self.mgr.complete_load(keys, ctx)
            for k in keys:
                self.active_load_refs[k] -= 1
                assert self.active_load_refs[k] >= 0
                if self.active_load_refs[k] == 0:
                    del self.active_load_refs[k]

        @rule(req_idx=st.integers(0, num_reqs - 1))
        def finish_request(self, req_idx: int) -> None:
            rid = req_ids[req_idx]
            ctx = self.active_reqs.pop(rid, ReqContext(req_id=rid))
            self.mgr.on_request_finished(ctx)

        @rule()
        def schedule_end_and_stats(self) -> None:
            self.mgr.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(),
                    preempted_req_ids=(),
                    live_plan_req_ids=tuple(self.active_reqs.keys()),
                )
            )
            stats = self.mgr.get_stats()
            assert stats is not None
            _ = list(self.mgr.take_events())

        @rule()
        def reset_cache(self) -> None:
            self.mgr.reset_cache()
            # Pre-reset transfers are dropped by scheduler's stale_job_threshold
            self.pending_stores.clear()
            self.pending_loads.clear()
            self.pending_store_keys.clear()
            self.active_load_refs.clear()
            self.failed_keys.clear()

        @invariant()
        def check_manager_invariants(self) -> None:
            mgr = self.mgr
            policy = mgr._policy

            # Gather all resident chunks from policy
            if isinstance(policy, LRUCachePolicy):
                resident = policy.chunks
                # Every evictable key must be in chunks with ref_cnt == 0
                evictable_keys = {k for k, c in resident.items() if c.ref_cnt == 0}
                assert set(policy._evictable.keys()) == evictable_keys, (
                    f"LRU _evictable mismatch: {set(policy._evictable.keys())} vs {evictable_keys}"
                )
            elif isinstance(policy, ARCCachePolicy):
                # T1 and T2 must be disjoint
                assert policy.t1.keys().isdisjoint(policy.t2.keys()), (
                    "ARC t1 and t2 overlap!"
                )
                resident = {**policy.t1, **policy.t2}
                # B1 and B2 must be disjoint from each other and from T1|T2
                assert policy.b1.keys().isdisjoint(policy.b2.keys()), (
                    "ARC b1 and b2 overlap!"
                )
                assert policy.b1.keys().isdisjoint(resident.keys()), (
                    "ARC b1 overlaps resident!"
                )
                assert policy.b2.keys().isdisjoint(resident.keys()), (
                    "ARC b2 overlaps resident!"
                )
                assert 0.0 <= policy.target_t1_size <= policy.cache_capacity, (
                    f"ARC target_t1_size out of bounds: {policy.target_t1_size}"
                )
                evictable_keys = {k for k, c in resident.items() if c.ref_cnt == 0}
                assert set(policy._evictable.keys()) == evictable_keys, (
                    f"ARC _evictable mismatch: {set(policy._evictable.keys())} vs {evictable_keys}"
                )
            else:
                resident = {}

            # 1. Refcount & counter invariants
            actual_evictable = 0
            actual_write_pending = 0
            chunk_ids_in_use: list[int] = []
            for k, chunk in resident.items():
                assert chunk.ref_cnt >= -1, (
                    f"Negative ref_cnt < -1 for {k!r}: {chunk.ref_cnt}"
                )
                assert chunk.lease_cnt >= 0, (
                    f"Negative lease_cnt for {k!r}: {chunk.lease_cnt}"
                )
                chunk_ids_in_use.append(chunk.chunk_id)
                if chunk.ref_cnt == -1:
                    actual_write_pending += 1
                    assert k in self.pending_store_keys, (
                        f"Chunk {k!r} has ref_cnt=-1 but is not in pending_store_keys"
                    )
                elif chunk.ref_cnt == 0:
                    assert not chunk.invalidated, (
                        f"Invalidated chunk {k!r} still resident with ref_cnt==0!"
                    )
                    actual_evictable += 1
                    assert self.active_load_refs.get(k, 0) == 0, (
                        f"Chunk {k!r} has ref_cnt==0 but shadow active_load_refs={self.active_load_refs[k]}"
                    )
                else:
                    assert chunk.ref_cnt == self.active_load_refs.get(k, 0), (
                        f"Chunk {k!r} ref_cnt={chunk.ref_cnt} != shadow {self.active_load_refs.get(k, 0)}"
                    )

            assert mgr._num_evictable_cache_chunks == actual_evictable, (
                f"_num_evictable_cache_chunks={mgr._num_evictable_cache_chunks} != {actual_evictable}"
            )
            assert mgr._num_write_pending_chunks == actual_write_pending, (
                f"_num_write_pending_chunks={mgr._num_write_pending_chunks} != {actual_write_pending}"
            )

            # 2. Physical chunk pool conservation & uniqueness
            all_ids = (
                list(mgr._free_list)
                + chunk_ids_in_use
                + list(mgr._quarantined_chunk_ids)
            )
            assert len(all_ids) == len(set(all_ids)), (
                f"Duplicate chunk_id across free/resident/quarantined! "
                f"free={mgr._free_list}, resident={chunk_ids_in_use}, "
                f"quarantined={mgr._quarantined_chunk_ids}"
            )
            assert len(all_ids) == mgr._num_allocated_chunks, (
                f"Chunk pool leak/overcount: {len(all_ids)} != _num_allocated_chunks={mgr._num_allocated_chunks}"
            )
            assert mgr._num_allocated_chunks <= mgr._num_chunks, (
                f"Allocated more chunks ({mgr._num_allocated_chunks}) than capacity ({mgr._num_chunks})"
            )

            # 3. Retention gauge invariant
            assert mgr._retention.resident_retained <= len(resident), (
                f"resident_retained ({mgr._retention.resident_retained}) > resident ({len(resident)})"
            )

    return CPUOffloadStateMachine


def _run_tiering_fault_injection(report: SuiteReport) -> None:
    """Out-of-order & failure fault injection on TieringOffloadingManager."""
    import threading
    from typing import ClassVar

    from vllm.v1.kv_offload.base import (
        Locality,
        LookupResult,
        Medium,
        OffloadKey,
        ReqContext,
        ScheduleEndContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.config import OffloadAccessMode
    from vllm.v1.kv_offload.tiering.base import (
        JobResult,
        SecondaryTierManager,
        TransferJob,
    )
    from vllm.v1.kv_offload.tiering.manager import (
        CPUPrimaryTierOffloadingManager,
        TieringOffloadingManager,
    )

    class FaultInjectableSecondaryTier(SecondaryTierManager):
        """In-memory secondary tier with manual job completion & failure injection."""

        medium: ClassVar[Medium | None] = Medium.STORAGE
        allows_deferred_primary: ClassVar[bool] = True

        def __init__(self, lock: threading.Lock) -> None:
            self._offloading_spec = None
            self._primary_kv_view = memoryview(b"")
            self._block_size_bytes = 0
            self.tier_type = "mock_storage"
            self.locality = Locality.LOCAL
            self._bp_detector = None
            self.access_mode = OffloadAccessMode.READWRITE
            self.manager_lock = lock
            self.stored: set[OffloadKey] = set()
            self.pending_loads: list[TransferJob] = []
            self.pending_stores: list[TransferJob] = []
            self.completed: list[JobResult] = []

        def lookup(
            self, key: OffloadKey, req_context: ReqContext, *, record_sync: bool = True
        ) -> LookupResult:
            return LookupResult.HIT if key in self.stored else LookupResult.MISS

        def submit_load(self, job: TransferJob) -> bool:
            self.pending_loads.append(job)
            return True

        def submit_store(self, job: TransferJob) -> bool:
            self.pending_stores.append(job)
            return True

        def get_finished_jobs(self) -> list[JobResult]:
            out, self.completed = self.completed, []
            return out

        def drain_jobs(self) -> None:
            while self.pending_stores:
                self.complete_store_job(0, success=False)
            while self.pending_loads:
                self.complete_load_job(0, success=False)

        def complete_store_job(self, idx: int = 0, success: bool = True) -> None:
            job = self.pending_stores.pop(idx)
            keys = job.keys
            if success:
                self.stored.update(keys)
            self.completed.append(JobResult(job_id=job.job_id, success=success))

        def complete_load_job(self, idx: int = 0, success: bool = True) -> None:
            job = self.pending_loads.pop(idx)
            _ = job.chunk_ids
            self.completed.append(JobResult(job_id=job.job_id, success=success))

        def reset_cache(self) -> None:
            self.stored.clear()
            self.pending_loads.clear()
            self.pending_stores.clear()
            self.completed.clear()

    for scenario in ("failed_promotion_and_retry", "out_of_order_and_reset"):
        report.cases_run += 1
        try:
            lock = threading.Lock()
            primary = CPUPrimaryTierOffloadingManager(
                num_chunks=2,
                mmap_region=None,
                cache_policy="lru",
                enable_events=True,
            )
            sec = FaultInjectableSecondaryTier(lock)
            mgr = TieringOffloadingManager(
                lock=lock,
                primary_tier=primary,
                secondary_tiers=[sec],
                tier_poll_interval_s=0.0,
            )
            try:
                k0 = make_offload_key(b"tier-0", 0)
                k1 = make_offload_key(b"tier-1", 0)
                k2 = make_offload_key(b"tier-2", 0)
                ctx1 = ReqContext(req_id="t-req-1")
                ctx2 = ReqContext(req_id="t-req-2")
                mgr.on_new_request(ctx1)
                mgr.on_new_request(ctx2)

                out = mgr.prepare_store(
                    [k0, k1], [16, 32], ctx1, trigger=StoreTrigger.ON_COMPUTE
                )
                assert out is not None and len(out.keys_to_store) == 2
                mgr.complete_store(
                    out.keys_to_store,
                    [16, 32],
                    ctx1,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=True,
                )
                mgr.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(),
                        preempted_req_ids=(),
                        live_plan_req_ids=("t-req-1", "t-req-2"),
                    )
                )
                while sec.pending_stores:
                    sec.complete_store_job(-1, success=True)
                mgr.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(),
                        preempted_req_ids=(),
                        live_plan_req_ids=("t-req-1", "t-req-2"),
                    )
                )

                out2 = mgr.prepare_store(
                    [k2], [16], ctx2, trigger=StoreTrigger.ON_COMPUTE
                )
                assert out2 is not None
                mgr.complete_store(
                    out2.keys_to_store,
                    [16],
                    ctx2,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=True,
                )

                if scenario == "failed_promotion_and_retry":
                    res = mgr.lookup(k0, ctx1)
                    if res in (
                        LookupResult.HIT,
                        LookupResult.RETRY,
                        LookupResult.HIT_PENDING,
                    ):
                        mgr.commit_hits([k0], [16], ctx1)
                        mgr.on_schedule_end(
                            ScheduleEndContext(
                                new_req_ids=(),
                                preempted_req_ids=(),
                                live_plan_req_ids=("t-req-1", "t-req-2"),
                            )
                        )
                        while sec.pending_loads:
                            sec.complete_load_job(0, success=False)
                        mgr.on_schedule_end(
                            ScheduleEndContext(
                                new_req_ids=(),
                                preempted_req_ids=(),
                                live_plan_req_ids=("t-req-1", "t-req-2"),
                            )
                        )
                        assert primary._num_write_pending_chunks == 0, (
                            f"Leaked write_pending_chunks={primary._num_write_pending_chunks} "
                            "after failed promotion!"
                        )
                else:
                    mgr.lookup(k0, ctx1)
                    mgr.commit_hits([k0], [16], ctx1)
                    mgr.reset_cache()
                    assert primary._num_write_pending_chunks == 0, (
                        f"Leaked write_pending_chunks={primary._num_write_pending_chunks} "
                        "after reset_cache!"
                    )
                    assert primary.num_deferred_release_chunks == 0

                mgr.on_request_finished(ctx1)
                mgr.on_request_finished(ctx2)
                report.cases_passed += 1
            finally:
                mgr.shutdown()
        except Exception as e:
            _record(
                report,
                f"TieringOffloadingManager[{scenario}]",
                "invariant_violation",
                f"{type(e).__name__}: {e}",
                {"scenario": scenario},
                _tb(),
            )


def _run_offloading_connector_scheduler_fault_injection(report: SuiteReport) -> None:
    """Fault-injection tests on real OffloadingConnectorScheduler state machine."""
    from unittest.mock import MagicMock

    import torch

    from vllm.config import (
        CacheConfig,
        KVTransferConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingWorkerMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import (
        BlockHash,
        KVCacheBlock,
        get_request_block_hasher,
        init_none_hash,
    )
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheLayerConfig,
        KVCacheStage,
        KVCacheTensor,
    )
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    def _make_scheduler() -> OffloadingConnectorScheduler:
        init_none_hash(hash)
        attn_spec = AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=16,
            dtype=torch.float16,
        )
        group = KVCacheGroup.from_layers(
            {"layer.0": KVCacheLayerConfig(FullAttentionManager.config(), attn_spec)}
        )
        page = attn_spec.page_size_bytes
        kv_cache_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=64 * page,
                    layers=["layer.0"],
                    layer_stride=64 * page,
                    block_stride=page,
                )
            ],
            kv_cache_groups=[group],
            global_kv_cache_groups=(group,),
            pipeline_stages=(
                KVCacheStage(layers=frozenset({"layer.0"}), bytes_per_block=page),
            ),
        )
        offload_cfg = OffloadingConfig(
            groups=(
                OffloadingGroupConfig(
                    tokens_per_block=16,
                    layer_names=("layer.0",),
                    group_id=0,
                ),
            ),
            worker_kv_bytes_per_block=page,
            enable_kv_cache_events=False,
            extra_config={"cpu_bytes_to_use": 4 * 1024 * 1024},
            engine_id="hunt-r1-engine",
            model=OffloadingModelConfig(
                name="dummy-model", dtype="float16", max_model_len=256
            ),
            cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
            parallel=OffloadingParallelConfig(
                rank=0,
                world_size=1,
                local_world_size=1,
                tp_size=1,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                data_parallel_index=0,
                data_parallel_size=1,
                data_parallel_rank_local=None,
                is_parallelism_agnostic=True,
            ),
        )
        vllm_config = MagicMock(spec=VllmConfig)
        vllm_config.cache_config = CacheConfig(
            block_size=16,
            enable_prefix_caching=True,
            prefix_caching_hash_algo="sha256",
        )
        vllm_config.parallel_config = ParallelConfig()
        vllm_config.scheduler_config = MagicMock(spec=SchedulerConfig)
        vllm_config.scheduler_config.max_num_batched_tokens = 256
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.model_config = MagicMock(spec=ModelConfig)
        vllm_config.model_config.is_hybrid = False
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
        )
        vllm_config.num_hash_lookahead_tokens = 0
        spec = CPUOffloadingSpec(offload_cfg)
        return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)

    def _make_req(req_id: str, token_ids: list[int]) -> Request:
        return Request(
            request_id=req_id,
            prompt_token_ids=token_ids,
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256),
        )

    def _make_blocks(block_ids: list[int], prefix: bytes) -> KVCacheBlocks:
        blks = []
        for idx, bid in enumerate(block_ids):
            b = KVCacheBlock(block_id=bid)
            b.block_hash = BlockHash(prefix + idx.to_bytes(4, "big"))
            blks.append(b)
        return KVCacheBlocks(blocks=(blks,))

    # Test 1: Out-of-order store completions (job 2 succeeds, job 1 fails) + request_finished mid-flight
    report.cases_run += 1
    try:
        sched = _make_scheduler()
        r1 = _make_req("sched-r1", list(range(32)))
        r2 = _make_req("sched-r2", list(range(100, 132)))
        b1 = _make_blocks([1, 2], b"h1-")
        b2 = _make_blocks([3, 4], b"h2-")

        sched.on_new_request(r1)
        sched.get_num_new_matched_tokens(r1, 0)
        sched.update_state_after_alloc(r1, b1, 0)
        sched.on_new_request(r2)
        sched.get_num_new_matched_tokens(r2, 0)
        sched.update_state_after_alloc(r2, b2, 0)

        r1.num_computed_tokens = 32
        r2.num_computed_tokens = 32
        sched_out = MagicMock(spec=SchedulerOutput)
        sched_out.scheduled_new_reqs = []
        sched_out.scheduled_cached_reqs = MagicMock()
        sched_out.scheduled_cached_reqs.req_ids = ["sched-r1", "sched-r2"]
        sched_out.num_scheduled_tokens = {"sched-r1": 32, "sched-r2": 32}
        sched_out.preempted_req_ids = set()
        sched_out.finished_req_ids = set()

        meta = sched.build_connector_meta(sched_out)
        job_ids = list(meta.store_jobs.keys())

        delay_r1, _ = sched.request_finished(r1, [1, 2])
        if job_ids:
            if len(job_ids) >= 2:
                out_meta = OffloadingWorkerMetadata(
                    completed_jobs={job_ids[-1]: 1, job_ids[0]: 1},
                    failed_jobs={job_ids[0]},
                )
            else:
                out_meta = OffloadingWorkerMetadata(
                    completed_jobs={job_ids[0]: 1},
                    failed_jobs={job_ids[0]},
                )
            sched.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=out_meta)
            )
            if delay_r1:
                finished_sending, _ = sched.get_finished(set())
                assert "sched-r1" in (finished_sending or set()), (
                    "request_finished(delay=True) lost finished_sending notification after failed store!"
                )
        sched.request_finished(r2, [3, 4])
        assert sched.manager._num_write_pending_chunks == 0, (
            f"Leaked write_pending_chunks={sched.manager._num_write_pending_chunks}"
        )
        report.cases_passed += 1
    except Exception as e:
        _record(
            report,
            "OffloadingConnectorScheduler[out_of_order_and_delay_free]",
            "scheduler_fault_violation",
            f"{type(e).__name__}: {e}",
            {"scenario": "out_of_order_store_failure_and_request_finished"},
            _tb(),
        )

    # Test 2: reset_cache() while store jobs are in-flight -> stale job fence cleanup
    report.cases_run += 1
    try:
        sched = _make_scheduler()
        r1 = _make_req("reset-r1", list(range(32)))
        b1 = _make_blocks([5, 6], b"hr-")
        sched.on_new_request(r1)
        sched.get_num_new_matched_tokens(r1, 0)
        sched.update_state_after_alloc(r1, b1, 0)
        r1.num_computed_tokens = 32
        sched_out = MagicMock(spec=SchedulerOutput)
        sched_out.scheduled_new_reqs = []
        sched_out.scheduled_cached_reqs = MagicMock()
        sched_out.scheduled_cached_reqs.req_ids = ["reset-r1"]
        sched_out.num_scheduled_tokens = {"reset-r1": 32}
        sched_out.preempted_req_ids = set()
        sched_out.finished_req_ids = set()
        meta = sched.build_connector_meta(sched_out)
        in_flight = list(meta.store_jobs.keys())

        sched.reset_cache()
        if in_flight:
            sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=OffloadingWorkerMetadata(
                        completed_jobs={jid: 1 for jid in in_flight},
                        fatal_jobs={in_flight[0]},
                    )
                )
            )
        sched.request_finished(r1, [5, 6])
        assert sched.manager._num_write_pending_chunks == 0
        report.cases_passed += 1
    except Exception as e:
        _record(
            report,
            "OffloadingConnectorScheduler[reset_fence_fatal]",
            "scheduler_fault_violation",
            f"{type(e).__name__}: {e}",
            {"scenario": "reset_cache_with_fatal_in_flight_store"},
            _tb(),
        )


def run_suite(max_examples: int = 40) -> SuiteReport:
    """Run the KV offload stateful fuzzing & fault-injection suite."""
    t0 = time.monotonic()
    report = SuiteReport(suite="kv_offload")

    configs = [
        # (policy, capacity, enable_events, store_threshold, max_tracker_size)
        ("lru", 1, True, 1, 8),
        ("lru", 2, True, 1, 8),
        ("lru", 4, True, 2, 3),
        ("arc", 1, True, 1, 8),
        ("arc", 2, True, 1, 8),
        ("arc", 4, False, 2, 3),
        ("arc", 6, True, 3, 4),
    ]

    per_cfg_examples = max(5, max_examples // len(configs))
    for policy, cap, events, thresh, tracker in configs:
        target = f"CPUOffloadingManager[policy={policy},cap={cap},thresh={thresh}]"
        report.cases_run += 1
        try:
            sm_cls = _build_cpu_offload_state_machine(
                num_chunks=cap,
                cache_policy=policy,
                enable_events=events,
                store_threshold=thresh,
                max_tracker_size=tracker,
            )
            run_state_machine_as_test(
                sm_cls,
                settings=settings(
                    max_examples=per_cfg_examples,
                    stateful_step_count=35,
                    suppress_health_check=[
                        HealthCheck.too_slow,
                        HealthCheck.filter_too_much,
                    ],
                    deadline=None,
                ),
            )
            report.cases_passed += 1
        except Exception as e:
            _record(
                report,
                target,
                "state_machine_violation",
                f"{type(e).__name__}: {e}",
                {
                    "policy": policy,
                    "num_chunks": cap,
                    "enable_events": events,
                    "store_threshold": thresh,
                    "max_tracker_size": tracker,
                },
                _tb(),
            )

    _run_tiering_fault_injection(report)
    _run_offloading_connector_scheduler_fault_injection(report)
    report.duration_s = time.monotonic() - t0
    return report


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description="KV offload stateful fuzzing suite")
    p.add_argument("--max-examples", type=int, default=40)
    args = p.parse_args()
    rep = run_suite(max_examples=args.max_examples)
    print(json.dumps(rep.to_dict(), indent=2, default=str))
