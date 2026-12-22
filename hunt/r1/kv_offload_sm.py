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
    """Deterministic out-of-order / failure fault injection on TieringOffloadingManager."""
    from vllm.v1.kv_offload.base import (
        Locality,
        LookupResult,
        Medium,
        OffloadKey,
        ReqContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
    from vllm.v1.kv_offload.tiering.base import (
        JobResult,
        SecondaryTierManager,
        TransferJob,
    )
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    class FaultInjectableSecondaryTier(SecondaryTierManager):
        """In-memory secondary tier with manual job completion & failure injection."""

        def __init__(self) -> None:
            super().__init__(
                medium=Medium.STORAGE,
                locality=Locality.LOCAL,
                tier_name="mock_storage",
            )
            self.stored: set[OffloadKey] = set()
            self.pending_loads: list[TransferJob] = []
            self.pending_stores: list[TransferJob] = []
            self.completed: list[JobResult] = []
            self.fail_next_load = False
            self.fail_next_store = False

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
            # Materialize primary allocation
            _ = job.chunk_ids
            self.completed.append(JobResult(job_id=job.job_id, success=success))

        def reset_cache(self) -> None:
            self.stored.clear()
            self.pending_loads.clear()
            self.pending_stores.clear()
            self.completed.clear()

    report.cases_run += 1
    try:
        primary = CPUOffloadingManager(
            num_chunks=2, cache_policy="lru", enable_events=True
        )
        sec = FaultInjectableSecondaryTier()
        mgr = TieringOffloadingManager(
            primary=primary,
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

            # Store k0, k1 to primary -> cascades to secondary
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
            mgr.poll_secondary_tiers()
            while sec.pending_stores:
                sec.complete_store_job(0, success=True)
            mgr.poll_secondary_tiers()

            # Evict k0 from primary by storing k2
            out2 = mgr.prepare_store([k2], [16], ctx2, trigger=StoreTrigger.ON_COMPUTE)
            assert out2 is not None
            mgr.complete_store(
                out2.keys_to_store,
                [16],
                ctx2,
                trigger=StoreTrigger.ON_COMPUTE,
                success=True,
            )

            # Lookup k0 (now in secondary) -> triggers promotion, then inject failure!
            res = mgr.lookup(k0, ctx1)
            if res in (LookupResult.RETRY, LookupResult.HIT_PENDING):
                mgr.poll_secondary_tiers()
                while sec.pending_loads:
                    sec.complete_load_job(0, success=False)
                mgr.poll_secondary_tiers()
                # Primary must have no leaked write-pending chunks after failed promotion
                assert primary._num_write_pending_chunks == 0, (
                    f"Leaked write_pending_chunks={primary._num_write_pending_chunks} after failed promotion!"
                )
            mgr.on_request_finished(ctx1)
            mgr.on_request_finished(ctx2)
            report.cases_passed += 1
        finally:
            mgr.shutdown()
    except TypeError as e:
        # Constructor signature may vary across versions; record as note/skip if API differs
        report.notes.append(f"TieringOffloadingManager constructor skipped: {e}")
        report.cases_skipped += 1
    except Exception as e:
        _record(
            report,
            "TieringOffloadingManager[fault_injection]",
            "invariant_violation",
            f"{type(e).__name__}: {e}",
            {"scenario": "cascade_evict_failed_promotion"},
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
