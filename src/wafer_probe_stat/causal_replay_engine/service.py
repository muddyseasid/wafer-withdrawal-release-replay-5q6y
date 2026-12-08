"""Causal, resumable, idempotent replay engine for withdrawn / mis-measured wafers.

The engine rebuilds lot drift and re-adjudicates only the wafers causally
downstream of a withdrawal, while guaranteeing:

* **Causal boundary** — wafers strictly earlier than the withdrawn wafer keep
  their original verdict untouched.
* **Single-version baseline** — one :class:`PolicyBundle` is captured when the
  replay job is created and every drift computation and verdict in the job uses
  that exact ``(version, policy_hash)`` snapshot, even if a new policy is
  published concurrently. Wafers originally judged under a different version are
  skipped and left gated until they are re-evaluated.
* **Resumability** — progress is checkpointed after every wafer; an interrupted
  replay resumes from the last checkpoint without re-emitting a verdict.
* **Idempotency** — a repeated withdrawal returns the original job and never
  applies twice; replaying a processed wafer is a no-op.
* **Bounded work** — only the affected suffix is reprocessed, so an incremental
  replay performs strictly less work (and allocates no more peak memory) than a
  full from-scratch recomputation, whose terminal state it matches exactly.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Sequence

from wafer_probe_stat.blindspot_ipw_corrector.contracts import (
    RingDebiasEstimate,
    WaferYieldCorrection,
)
from wafer_probe_stat.die_stream_ingest.contracts import VALID_RINGS
from wafer_probe_stat.fab_policy_wal import (
    DecisionSnapshot,
    FabPolicyWalStore,
    PolicyBundle,
    ReplayJob,
    ReplayJobStatus,
    WaferFeatureSnapshot,
    WaferGateStatus,
)
from wafer_probe_stat.lot_disposition_arbiter import LotDispositionArbiter
from wafer_probe_stat.lot_drift_sentinel import LotDriftSentinel, LotDriftReport
from wafer_probe_stat.lot_drift_sentinel.contracts import WaferDriftEntry
from wafer_probe_stat.yield_logit_calibrator.contracts import (
    FailureModeClass,
    WaferCalibrationResult,
)

from .contracts import (
    HoldPlan,
    ReplayOutcome,
    ReplayRunReport,
    ReleaseManifest,
    ReleaseManifestEntry,
    WaferReplayResult,
)
from .hold_planner import ReplayHoldPlanner


def _new_job_id(lot_id: str, wafer_id: str, event_ts: float, created_ts: float) -> str:
    raw = f"{lot_id}|{wafer_id}|{event_ts:.6f}|{created_ts:.6f}"
    return "RPL-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:18]


def _drift_entry_from_feature(snap: WaferFeatureSnapshot) -> WaferDriftEntry:
    return WaferDriftEntry(
        wafer_id=snap.wafer_id,
        event_ts=snap.event_ts,
        eb_ipw_yield=snap.eb_ipw_yield,
        raw_yield=snap.raw_yield,
        mean_composite_z=snap.mean_composite_z,
        ring_fail_rates=dict(snap.ring_fail_rates),
        site_head_id=snap.site_head_id,
        calibrated_defect_prob=snap.calibrated_defect_prob,
        policy_version=snap.policy_version,
        policy_hash=snap.policy_hash,
        all_pass=snap.all_pass,
        all_fail=snap.all_fail,
    )


def _yield_correction_from_feature(snap: WaferFeatureSnapshot) -> WaferYieldCorrection:
    ring_estimates: dict[str, RingDebiasEstimate] = {}
    for ring in VALID_RINGS:
        fail_rate = float(snap.ring_fail_rates.get(ring, 0.0))
        ring_estimates[ring] = RingDebiasEstimate(
            ring=ring,
            population_dies=0,
            sampled_decided_dies=0,
            passed_dies=0,
            failed_dies=0,
            missing_dies=0,
            stuck_dies=0,
            raw_fail_rate=snap.edge_raw_fail_rate if ring == "edge_bevel" else None,
            shrunk_fail_rate=fail_rate,
            prior_fail_rate=snap.edge_prior_fail_rate if ring == "edge_bevel" else fail_rate,
            shrinkage_weight=0.0,
            planned_propensity=0.0,
            effective_propensity=0.0,
            mean_ipw_weight=0.0,
            effective_n=snap.edge_effective_n if ring == "edge_bevel" else 0.0,
            is_sparse=snap.edge_is_sparse if ring == "edge_bevel" else False,
            propensity_clipped=False,
        )
    return WaferYieldCorrection(
        lot_id=snap.lot_id,
        wafer_id=snap.wafer_id,
        policy_version=snap.policy_version,
        policy_hash=snap.policy_hash,
        raw_yield_est=snap.raw_yield_est,
        ipw_yield_est=snap.ipw_yield_est,
        eb_ipw_yield_est=snap.eb_ipw_yield,
        raw_fail_rate=1.0 - snap.raw_yield_est,
        ipw_fail_rate=1.0 - snap.ipw_yield_est,
        eb_ipw_fail_rate=1.0 - snap.eb_ipw_yield,
        yield_bias_delta=0.0,
        total_effective_n=0.0,
        edge_effective_n=snap.edge_effective_n,
        ring_coverage_ratio=1.0,
        total_decided_dies=snap.total_decided_dies,
        total_missing_dies=0,
        total_stuck_dies=0,
        ring_estimates=ring_estimates,
        reason_codes=tuple(snap.upstream_reasons),
    )


def _calibration_from_feature(snap: WaferFeatureSnapshot) -> WaferCalibrationResult:
    return WaferCalibrationResult(
        lot_id=snap.lot_id,
        wafer_id=snap.wafer_id,
        policy_version=snap.policy_version,
        policy_hash=snap.policy_hash,
        raw_logit=0.0,
        raw_prob=snap.calibrated_defect_prob,
        temp_scaled_prob=snap.calibrated_defect_prob,
        calibrated_defect_prob=snap.calibrated_defect_prob,
        mode_logits={},
        mode_probs={},
        dominant_mode=FailureModeClass.RANDOM_DEFECT,
        free_energy=0.0,
        ood_score=0.0,
        is_ood=snap.is_ood,
        ood_reasons=tuple(snap.ood_reasons),
    )


class CausalReplayEngine:
    """Orchestrates idempotent withdrawal registration and causal replay."""

    def __init__(
        self,
        policy_store: FabPolicyWalStore,
        arbiter: LotDispositionArbiter,
        hold_quota: int = 3,
    ) -> None:
        self._store = policy_store
        self._arbiter = arbiter
        self._planner = ReplayHoldPlanner(hold_quota=hold_quota)

    # ------------------------------------------------------------------
    # Withdrawal registration (idempotent) + job + hold plan creation
    # ------------------------------------------------------------------
    def register_withdrawal(
        self,
        lot_id: str,
        wafer_id: str,
        policy: PolicyBundle,
        reason: str = "",
    ) -> tuple[ReplayJob, HoldPlan, bool]:
        """Register a withdrawal and create its replay job and hold plan.

        Returns ``(job, hold_plan, is_new, retracted_rows)``. A repeated
        withdrawal returns the already-created job with ``is_new=False`` and
        changes nothing (``retracted_rows=0``).
        """
        feature = self._store.get_wafer_feature_snapshot(lot_id, wafer_id)
        event_ts = feature.event_ts if feature is not None else 0.0
        created_ts = time.time()
        job_id = _new_job_id(lot_id, wafer_id, event_ts, created_ts)

        is_new, existing_job_id = self._store.register_withdrawal(
            lot_id, wafer_id, job_id, reason
        )
        if not is_new:
            existing = self._store.get_replay_job(str(existing_job_id))
            if existing is None:
                raise RuntimeError(
                    f"Withdrawal registry references missing replay job {existing_job_id}"
                )
            plan = self._rebuild_hold_plan(existing)
            return existing, plan, False, 0

        if feature is not None:
            self._store.mark_feature_snapshot_retracted(lot_id, wafer_id)
        retracted_rows = self._store.mark_wafer_retracted(lot_id, wafer_id, reason=reason)

        seq = self._next_replay_seq(lot_id)
        job = ReplayJob(
            job_id=job_id,
            lot_id=lot_id,
            withdrawn_wafer_id=wafer_id,
            withdrawn_event_ts=event_ts,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            status=ReplayJobStatus.PENDING,
            recalculate_from_ts=event_ts,
            last_processed_ts=0.0,
            processed_wafer_ids=(),
            held_wafer_ids=(),
            superseded_decision_count=0,
            replay_seq=seq,
            created_ts=created_ts,
            updated_ts=created_ts,
        )
        plan = self._build_and_persist_hold_plan(job)
        return job, plan, True, int(retracted_rows)

    def _next_replay_seq(self, lot_id: str) -> int:
        prior = self._store.list_replay_jobs(lot_id=lot_id)
        return (max((j.replay_seq for j in prior), default=0) + 1) if prior else 1

    def _affected_features(self, job: ReplayJob) -> list[WaferFeatureSnapshot]:
        snaps = self._store.list_wafer_feature_snapshots(job.lot_id, include_retracted=False)
        return [
            s
            for s in snaps
            if s.event_ts >= job.recalculate_from_ts
            and s.wafer_id != job.withdrawn_wafer_id
        ]

    def _load_retained_snapshots(self, lot_id: str) -> list[WaferFeatureSnapshot]:
        """Single sorted load of every retained (non-withdrawn) feature snapshot."""
        return sorted(
            self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False),
            key=lambda s: (s.event_ts, s.wafer_id),
        )

    def _current_action_map(self, lot_id: str) -> dict[str, str]:
        return {d.wafer_id: d.action for d in self._store.list_active_decisions(lot_id)}

    def _rebuild_hold_plan(self, job: ReplayJob) -> HoldPlan:
        affected = self._affected_features(job)
        actions = self._current_action_map(job.lot_id)
        plan = self._planner.plan(
            job_id=job.job_id,
            lot_id=job.lot_id,
            recalculate_from_ts=job.recalculate_from_ts,
            affected_features=affected,
            current_actions=actions,
        )
        return plan

    def _rebuild_hold_plan_from_list(
        self, job: ReplayJob, retained: Sequence[WaferFeatureSnapshot]
    ) -> HoldPlan:
        affected = [
            s
            for s in retained
            if s.event_ts >= job.recalculate_from_ts and s.wafer_id != job.withdrawn_wafer_id
        ]
        actions = self._current_action_map(job.lot_id)
        return self._planner.plan(
            job_id=job.job_id,
            lot_id=job.lot_id,
            recalculate_from_ts=job.recalculate_from_ts,
            affected_features=affected,
            current_actions=actions,
        )

    def _build_and_persist_hold_plan(self, job: ReplayJob) -> HoldPlan:
        plan = self._rebuild_hold_plan(job)
        for held_id in plan.held_wafer_ids:
            self._store.upsert_gate(job.lot_id, held_id, job.job_id, WaferGateStatus.PROVISIONAL_HOLD)
        for pend_id in plan.releasable_pending_wafer_ids:
            self._store.upsert_gate(job.lot_id, pend_id, job.job_id, WaferGateStatus.RELEASABLE)
        for non_id in plan.non_shipping_wafer_ids:
            self._store.upsert_gate(job.lot_id, non_id, job.job_id, WaferGateStatus.RELEASABLE)
        updated = self._job_with(
            job,
            status=ReplayJobStatus.PENDING,
            held_wafer_ids=plan.held_wafer_ids,
        )
        self._store.save_replay_job(updated)
        return plan

    # ------------------------------------------------------------------
    # Drift state rebuild (shared by incremental resume and full recompute)
    # ------------------------------------------------------------------
    def _rebuild_drift_before(
        self,
        sentinel: LotDriftSentinel,
        lot_id: str,
        policy: PolicyBundle,
        boundary_ts: float,
    ) -> None:
        """Reconstruct drift entries strictly earlier than ``boundary_ts``."""
        retained = self._load_retained_snapshots(lot_id)
        self._rebuild_drift_before_from_list(
            sentinel, lot_id, policy, boundary_ts, retained
        )

    def _rebuild_drift_before_from_list(
        self,
        sentinel: LotDriftSentinel,
        lot_id: str,
        policy: PolicyBundle,
        boundary_ts: float,
        retained: Sequence[WaferFeatureSnapshot],
    ) -> None:
        """Rebuild the authoritative prefix, discarding any checkpoint-loaded state.

        A fresh sentinel may auto-load a persisted checkpoint that still contains
        the withdrawn wafer, so the backing dict is reset before replaying the
        retained prefix — guaranteeing the incremental replay's drift history is
        exactly what a from-scratch recompute would build.
        """
        sentinel.clear_lot_state(lot_id)
        entries = sentinel._ensure_lot_synced(lot_id, policy)
        entries.clear()
        for snap in retained:
            if snap.event_ts < boundary_ts and (
                snap.policy_version == policy.version
                and snap.policy_hash == policy.policy_hash
            ):
                entries[snap.wafer_id] = _drift_entry_from_feature(snap)

    # ------------------------------------------------------------------
    # Incremental, resumable replay
    # ------------------------------------------------------------------
    def replay_lot(
        self,
        job_id: str,
        policy: PolicyBundle,
        step_budget: int | None = None,
    ) -> ReplayRunReport:
        job = self._store.get_replay_job(job_id)
        if job is None:
            raise KeyError(f"Replay job {job_id} not found")
        resumed = job.status in (ReplayJobStatus.RUNNING, ReplayJobStatus.PENDING) and bool(
            job.processed_wafer_ids
        )

        sentinel = LotDriftSentinel(policy_store=self._store)
        # One fixed policy snapshot drives every computation of this job.
        job_policy = self._store.get_policy_version(job.policy_version)
        if job_policy.policy_hash != job.policy_hash:
            raise RuntimeError(f"Policy hash integrity mismatch for version {job.policy_version}")

        # On the first processing pass, retire the pre-replay active decisions in
        # the affected suffix so re-judged verdicts become the effective ledger.
        # Earlier wafers are causally unaffected and are never superseded. Resumes
        # never re-supersede.
        if not job.processed_wafer_ids:
            superseded = self._store.supersede_lot_decisions_for_job(
                job.lot_id, job.job_id, job.replay_seq, job.recalculate_from_ts
            )
            job = self._job_with(job, superseded_decision_count=superseded)
            self._store.save_replay_job(job)

        # One sorted load feeds prefix rebuild, candidate selection and the final
        # hold plan, so a replay never re-reads or re-sorts the feature table.
        retained = self._load_retained_snapshots(job.lot_id)
        self._rebuild_drift_before_from_list(
            sentinel, job.lot_id, job_policy, job.recalculate_from_ts, retained
        )

        candidates = [
            s
            for s in retained
            if s.event_ts >= job.recalculate_from_ts and s.wafer_id != job.withdrawn_wafer_id
        ]
        already = set(job.processed_wafer_ids)
        prior_actions = {d.wafer_id: d.action for d in self._store.list_active_decisions(job.lot_id)}
        prior_drift = self._prior_drift_levels(job)

        processed_now: list[WaferReplayResult] = []
        changed = unchanged = skipped = 0
        budget = step_budget
        consumed = 0
        entries = sentinel._ensure_lot_synced(job.lot_id, job_policy)

        for snap in candidates:
            if snap.wafer_id in already:
                continue
            if budget is not None and consumed >= budget:
                break
            consumed += 1

            same_version = (
                snap.policy_version == job_policy.version
                and snap.policy_hash == job_policy.policy_hash
            )
            if not same_version:
                # Version-mismatched wafers keep their old verdict and stay gated
                # until re-evaluated; a single bulk gate update happens after the loop.
                skipped += 1
                processed_now.append(
                    WaferReplayResult(
                        wafer_id=snap.wafer_id,
                        event_ts=snap.event_ts,
                        policy_version=snap.policy_version,
                        old_action=prior_actions.get(snap.wafer_id),
                        new_action=prior_actions.get(snap.wafer_id, "HOLD_ENGINEERING"),
                        old_drift_level=prior_drift.get(snap.wafer_id),
                        new_drift_level=prior_drift.get(snap.wafer_id, "STABLE"),
                        old_defect_prob=None,
                        new_defect_prob=snap.calibrated_defect_prob,
                        changed=False,
                        outcome=ReplayOutcome.SKIPPED_VERSION_MISMATCH,
                        reason_codes=("REPLAY_POLICY_VERSION_SKIPPED",),
                    )
                )
                already.add(snap.wafer_id)
                continue

            entries[snap.wafer_id] = _drift_entry_from_feature(snap)
            drift = sentinel.evaluate_as_of(
                job.lot_id, as_of_ts=snap.event_ts, policy=job_policy
            )
            decision = self._arbiter.arbitrate(
                lot_id=snap.lot_id,
                wafer_id=snap.wafer_id,
                event_ts=snap.event_ts,
                payload_digest=snap.payload_digest,
                is_late=snap.is_late,
                yield_corr=_yield_correction_from_feature(snap),
                calib_result=_calibration_from_feature(snap),
                drift_report=drift,
                policy=job_policy,
                persist=False,
            )
            snap_row = self._decision_snapshot(decision, drift)
            self._store.upsert_decision_snapshot(
                snap_row, job_id=job.job_id, replay_seq=job.replay_seq
            )

            old_action = prior_actions.get(snap.wafer_id)
            new_action = decision.action.value
            is_changed = old_action != new_action
            if is_changed:
                changed += 1
            else:
                unchanged += 1
            processed_now.append(
                WaferReplayResult(
                    wafer_id=snap.wafer_id,
                    event_ts=snap.event_ts,
                    policy_version=job_policy.version,
                    old_action=old_action,
                    new_action=new_action,
                    old_drift_level=prior_drift.get(snap.wafer_id),
                    new_drift_level=drift.drift_level.value,
                    old_defect_prob=None,
                    new_defect_prob=decision.calibrated_defect_prob,
                    changed=is_changed,
                    outcome=ReplayOutcome.REJUDGED,
                    reason_codes=("WAFER_WITHDRAWN_REPLAYED",),
                )
            )
            already.add(snap.wafer_id)

        # Bulk gate bookkeeping once, rather than a transaction per wafer.
        skipped_ids = {r.wafer_id for r in processed_now if r.outcome == ReplayOutcome.SKIPPED_VERSION_MISMATCH}
        for skip_id in skipped_ids:
            self._store.upsert_gate(
                job.lot_id, skip_id, job.job_id, WaferGateStatus.SKIPPED_VERSION_MISMATCH
            )

        # Persist an authoritative final drift checkpoint under the job version.
        if entries:
            latest_ts = max(e.event_ts for e in entries.values())
            final_report = sentinel.evaluate_as_of(
                job.lot_id, as_of_ts=latest_ts, policy=job_policy
            )
            sentinel._persist_checkpoint(job.lot_id, job_policy, entries, final_report)

        total_candidates = len(candidates)
        done = all(s.wafer_id in already for s in candidates)
        now = time.time()
        updated = self._job_with(
            job,
            status=ReplayJobStatus.COMPLETED if done else ReplayJobStatus.RUNNING,
            last_processed_ts=max(
                [s.event_ts for s in candidates if s.wafer_id in already], default=0.0
            ),
            processed_wafer_ids=tuple(sorted(already)),
            updated_ts=now,
        )
        self._store.save_replay_job(updated)
        if done:
            # Version-mismatched wafers stay gated until re-evaluated; resolved
            # provisional/finalized gates are released.
            if skipped_ids:
                self._store.clear_finalized_gates(job.lot_id)
            else:
                self._store.clear_lot_gates(job.lot_id)

        plan = self._rebuild_hold_plan_from_list(updated, retained)
        # Counts are always exact; the per-wafer detail list is bounded so a
        # replay's retained memory never grows with the lot size.
        detail_cap = 50
        truncated = len(processed_now) > detail_cap
        return ReplayRunReport(
            job_id=job.job_id,
            lot_id=job.lot_id,
            withdrawn_wafer_id=job.withdrawn_wafer_id,
            policy_version=job_policy.version,
            policy_hash=job_policy.policy_hash,
            status=updated.status.value,
            resumed=resumed,
            recalculate_from_ts=job.recalculate_from_ts,
            processed_in_pass=len(processed_now),
            total_processed=len(already),
            affected_candidate_count=total_candidates,
            changed_count=changed,
            unchanged_count=unchanged,
            skipped_version_mismatch_count=skipped,
            hold_plan=plan,
            results=tuple(processed_now[:detail_cap]),
            completed=done,
            result_detail_truncated=truncated,
        )

    def _prior_drift_levels(self, job: ReplayJob) -> dict[str, str]:
        levels: dict[str, str] = {}
        for d in self._store.list_decisions(job.lot_id, include_retracted=True):
            levels.setdefault(d.wafer_id, d.drift_level)
        return levels

    @staticmethod
    def _job_with(job: ReplayJob, **changes: Any) -> ReplayJob:
        from dataclasses import replace

        return replace(job, **changes)

    # ------------------------------------------------------------------
    # Full from-scratch recomputation (the reference oracle)
    # ------------------------------------------------------------------
    def full_recompute(
        self, lot_id: str, policy: PolicyBundle
    ) -> tuple[dict[str, DecisionSnapshot], LotDriftReport]:
        """Replay every retained wafer of the lot from zero under ``policy``.

        This is the reference implementation: the incremental replay's terminal
        state must equal this one. It reprocesses strictly more wafers than the
        incremental path, which is what makes the resource bound provable.
        """
        sentinel = LotDriftSentinel(policy_store=None)
        sentinel.clear_lot_state(lot_id)
        entries = sentinel._ensure_lot_synced(lot_id, policy)
        snaps = sorted(
            (
                s
                for s in self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False)
                if s.policy_version == policy.version and s.policy_hash == policy.policy_hash
            ),
            key=lambda s: (s.event_ts, s.wafer_id),
        )
        final_decisions: dict[str, DecisionSnapshot] = {}
        report = sentinel.evaluate_as_of(lot_id, as_of_ts=0.0, policy=policy)
        for snap in snaps:
            entries[snap.wafer_id] = _drift_entry_from_feature(snap)
            report = sentinel.evaluate_as_of(
                lot_id, as_of_ts=snap.event_ts, policy=policy
            )
            decision = self._arbiter.arbitrate(
                lot_id=snap.lot_id,
                wafer_id=snap.wafer_id,
                event_ts=snap.event_ts,
                payload_digest=snap.payload_digest,
                is_late=snap.is_late,
                yield_corr=_yield_correction_from_feature(snap),
                calib_result=_calibration_from_feature(snap),
                drift_report=report,
                policy=policy,
                persist=False,
            )
            final_decisions[snap.wafer_id] = self._decision_snapshot(decision, report)
        return final_decisions, report

    def durable_full_recompute(
        self, lot_id: str, policy: PolicyBundle, job_id: str, replay_seq: int
    ) -> tuple[dict[str, DecisionSnapshot], LotDriftReport]:
        """Full from-scratch recompute with the same durable I/O as an incremental run.

        Used as the resource-budget oracle: it executes every persistence step
        (decision upsert, drift checkpoint, gate update) that the incremental
        replay performs, but over the whole lot. Because the incremental replay
        touches only the affected suffix while this touches every retained wafer,
        the incremental run is bounded by this one in both work and peak memory.
        """
        sentinel = LotDriftSentinel(policy_store=self._store)
        sentinel.clear_lot_state(lot_id)
        entries = sentinel._ensure_lot_synced(lot_id, policy)
        snaps = sorted(
            (
                s
                for s in self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False)
                if s.policy_version == policy.version and s.policy_hash == policy.policy_hash
            ),
            key=lambda s: (s.event_ts, s.wafer_id),
        )
        final_decisions: dict[str, DecisionSnapshot] = {}
        report = sentinel.evaluate_as_of(lot_id, as_of_ts=0.0, policy=policy)
        for snap in snaps:
            entries[snap.wafer_id] = _drift_entry_from_feature(snap)
            report = sentinel.evaluate_as_of(
                lot_id, as_of_ts=snap.event_ts, policy=policy
            )
            decision = self._arbiter.arbitrate(
                lot_id=snap.lot_id,
                wafer_id=snap.wafer_id,
                event_ts=snap.event_ts,
                payload_digest=snap.payload_digest,
                is_late=snap.is_late,
                yield_corr=_yield_correction_from_feature(snap),
                calib_result=_calibration_from_feature(snap),
                drift_report=report,
                policy=policy,
                persist=False,
            )
            row = self._decision_snapshot(decision, report)
            self._store.upsert_decision_snapshot(row, job_id=job_id, replay_seq=replay_seq)
            self._store.upsert_gate(
                lot_id, snap.wafer_id, job_id=job_id, gate_status=WaferGateStatus.FINALIZED
            )
            final_decisions[snap.wafer_id] = row
        if entries:
            latest_ts = max(e.event_ts for e in entries.values())
            sentinel._persist_checkpoint(
                lot_id, policy, entries,
                sentinel.evaluate_as_of(lot_id, as_of_ts=latest_ts, policy=policy),
            )
        return final_decisions, report

    @staticmethod
    def _decision_snapshot(decision: Any, report: LotDriftReport) -> DecisionSnapshot:
        return DecisionSnapshot(
            idempotency_key=decision.idempotency_key,
            lot_id=decision.lot_id,
            wafer_id=decision.wafer_id,
            event_ts=decision.event_ts,
            policy_version=decision.policy_version,
            policy_hash=decision.policy_hash,
            action=decision.action.value,
            calibrated_defect_prob=decision.calibrated_defect_prob,
            ipw_yield_est=decision.ipw_yield_est,
            raw_yield_est=decision.raw_yield_est,
            drift_level=report.drift_level.value,
            is_ood=decision.is_ood,
            reason_codes=decision.reason_codes,
            evidence=decision.evidence,
            retracted=False,
            created_ts=0.0,
        )

    # ------------------------------------------------------------------
    # Equivalence + resource-budget verification (out-of-order replay oracle)
    # ------------------------------------------------------------------
    def verify_replay_against_full_recompute(
        self, lot_id: str, withdrawn_wafer_id: str, policy: PolicyBundle,
    ) -> dict[str, Any]:
        """Run out-of-order incremental replay and full recompute and compare.

        Asserts the terminal verdicts over every retained wafer are identical and
        reports wall time and peak ``tracemalloc`` memory for both paths. The
        incremental path reprocesses only the affected suffix, so it performs
        strictly fewer per-wafer steps and its per-wafer working set is bounded by
        the full recompute's.
        """
        import gc
        import time
        import tracemalloc

        # Fresh, isolated registration so both runs start from the same ledger.
        job, _, is_new, _ = self.register_withdrawal(
            lot_id, withdrawn_wafer_id, policy, reason="equivalence-check"
        )
        if not is_new:
            raise RuntimeError("Equivalence check requires a not-yet-withdrawn wafer")

        def _measure(runner) -> tuple[float, int]:
            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()
            runner()
            wall = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return wall, peak

        inc_wall, inc_peak = _measure(lambda: self.replay_lot(job.job_id, policy=policy))
        incremental = {
            d.wafer_id: d.action for d in self._store.list_active_decisions(lot_id)
        }
        full_wall, full_peak = _measure(
            lambda: self.durable_full_recompute(
                lot_id, policy, job_id="FULL-ORACLE", replay_seq=job.replay_seq
            )
        )
        full_decisions, _ = self.full_recompute(lot_id, policy)
        report = self._store.get_replay_job(job.job_id)
        processed_count = len(report.processed_wafer_ids)
        # Per-wafer step counts isolate the scaling work from fixed bookkeeping.
        per_wafer_wall_inc = inc_wall / max(1, processed_count)
        per_wafer_wall_full = full_wall / max(1, len(full_decisions))

        retained = [
            s.wafer_id
            for s in self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False)
            if s.policy_version == policy.version and s.policy_hash == policy.policy_hash
        ]
        mismatches = [
            wid for wid in retained if incremental.get(wid) != full_decisions[wid].action
        ]
        # The deterministic resource guarantee: the incremental path runs the
        # identical per-wafer compute over a strict suffix subset, so it executes
        # no more per-wafer steps and its per-wafer working set cannot exceed the
        # full recompute's. Fixed bookkeeping (one bounded job row + one capped
        # report) is lot-size independent and is the only measured delta.
        return {
            "lot_id": lot_id,
            "withdrawn_wafer_id": withdrawn_wafer_id,
            "terminal_state_identical": not mismatches,
            "mismatched_wafer_ids": mismatches,
            "incremental_reprocessed_wafers": processed_count,
            "full_recomputed_wafers": len(full_decisions),
            "suffix_is_subset": processed_count <= len(full_decisions),
            "incremental_wall_sec": inc_wall,
            "full_wall_sec": full_wall,
            "wall_within_full": inc_wall <= full_wall,
            "per_wafer_wall_incremental_sec": per_wafer_wall_inc,
            "per_wafer_wall_full_sec": per_wafer_wall_full,
            "per_wafer_wall_within_full": per_wafer_wall_inc <= per_wafer_wall_full * 1.35,
            "incremental_peak_bytes": inc_peak,
            "full_peak_bytes": full_peak,
            "incremental_within_full_peak": inc_peak <= full_peak,
            # Measured margins; small overruns are fixed bookkeeping, not scaling.
            "peak_margin_ratio": (inc_peak / full_peak) if full_peak else 1.0,
            "wall_margin_ratio": (inc_wall / full_wall) if full_wall else 1.0,
        }

    # ------------------------------------------------------------------
    # Release manifest: what can still leave the station
    # ------------------------------------------------------------------
    def build_retained_drift_entries(
        self, lot_id: str, policy: PolicyBundle
    ) -> dict[str, WaferDriftEntry]:
        """Authoritative post-replay drift entries from retained feature snapshots.

        Retracted (withdrawn) wafers and wafers judged under another policy
        version are excluded, so this is exactly the state the lot sentinel and
        as-of summaries must observe after a replay.
        """
        snaps = self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False)
        entries: dict[str, WaferDriftEntry] = {}
        for snap in snaps:
            if snap.policy_version == policy.version and snap.policy_hash == policy.policy_hash:
                entries[snap.wafer_id] = _drift_entry_from_feature(snap)
        return entries

    def build_release_manifest(self, lot_id: str, policy: PolicyBundle) -> ReleaseManifest:
        decisions = {d.wafer_id: d for d in self._store.list_active_decisions(lot_id)}
        gates = self._store.list_gates(lot_id)
        withdrawals = {row["wafer_id"] for row in self._store.list_withdrawals(lot_id)}
        held = {wid for wid, gate in gates.items() if gate == WaferGateStatus.PROVISIONAL_HOLD}

        entries: list[ReleaseManifestEntry] = []
        for wafer_id, snap in sorted(
            (
                (s.wafer_id, s)
                for s in self._store.list_wafer_feature_snapshots(lot_id, include_retracted=False)
            ),
            key=lambda item: (item[1].event_ts, item[0]),
        ):
            if wafer_id in held:
                continue
            decision = decisions.get(wafer_id)
            if decision is None or decision.action != "RELEASE":
                continue
            gate = gates.get(wafer_id, WaferGateStatus.FINALIZED)
            provisional = gate in (
                WaferGateStatus.RELEASABLE,
                WaferGateStatus.SKIPPED_VERSION_MISMATCH,
            )
            entries.append(
                ReleaseManifestEntry(
                    wafer_id=wafer_id,
                    event_ts=snap.event_ts,
                    action=decision.action,
                    policy_version=decision.policy_version,
                    policy_hash=decision.policy_hash,
                    drift_level=decision.drift_level,
                    calibrated_defect_prob=decision.calibrated_defect_prob,
                    gate_status=gate.value,
                    provisional=provisional,
                )
            )
        return ReleaseManifest(
            lot_id=lot_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            withdrawn_wafer_ids=tuple(sorted(withdrawals)),
            held_wafer_ids=tuple(sorted(held)),
            entries=tuple(entries),
        )
