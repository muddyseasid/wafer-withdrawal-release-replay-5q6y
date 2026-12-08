"""Priority-ordered wafer disposition arbiter balancing escape prevention and edge yield preservation."""

from __future__ import annotations

import hashlib
import time
from typing import Callable, Sequence

from wafer_probe_stat.blindspot_ipw_corrector.contracts import WaferYieldCorrection
from wafer_probe_stat.fab_policy_wal.contracts import DecisionSnapshot, PolicyBundle
from wafer_probe_stat.fab_policy_wal.service import FabPolicyWalStore
from wafer_probe_stat.lot_drift_sentinel.contracts import DriftLevel, LotDriftReport
from wafer_probe_stat.yield_logit_calibrator.contracts import WaferCalibrationResult

from .contracts import (
    DispositionAction,
    DispositionContext,
    DispositionDecision,
    DispositionRuleSpec,
)

RulePredicate = Callable[[DispositionContext, PolicyBundle], tuple[bool, tuple[str, ...]]]


def compute_decision_idempotency_key(
    lot_id: str,
    wafer_id: str,
    payload_digest: str,
    policy_version: int,
    policy_hash: str,
) -> str:
    raw = f"{lot_id}|{wafer_id}|{payload_digest}|v{policy_version}|{policy_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _rule_stop_consecutive_drift(
    ctx: DispositionContext, policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    stop_thresh = max(1, int(policy.disposition.get("stop_lot_consecutive_alerts", 2)))
    if ctx.consecutive_alerts >= stop_thresh:
        return True, ("CONSECUTIVE_LOT_DRIFT_STOP", "LOT_DRIFT_ALERT")
    if ctx.total_decided_dies >= 10 and ctx.eb_ipw_yield_est <= 0.50:
        return True, ("SEVERE_WAFER_YIELD_COLLAPSE",)
    return False, ()


def _rule_hold_ood(
    ctx: DispositionContext, _policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    if ctx.is_ood:
        return True, tuple(ctx.ood_reasons) or ("OOD_REJECTED",)
    return False, ()


def _rule_hold_high_risk(
    ctx: DispositionContext, policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    hold_max = float(policy.disposition.get("hold_max_prob", 0.68))
    retest_max = float(policy.disposition.get("retest_max_prob", 0.42))
    release_max = float(policy.disposition.get("release_max_prob", 0.18))
    if ctx.calibrated_defect_prob > hold_max:
        return True, ("CALIBRATED_RISK_HIGH",)
    if ctx.drift_level == DriftLevel.ALERT.value and ctx.calibrated_defect_prob > release_max:
        return True, ("LOT_DRIFT_ALERT", "CALIBRATED_RISK_ELEVATED")
    if ctx.calibrated_defect_prob > retest_max:
        return True, ("CALIBRATED_RISK_ABOVE_RETEST",)
    return False, ()


def _rule_preserve_sparse_edge(
    ctx: DispositionContext, policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    release_max = float(policy.disposition.get("release_max_prob", 0.18))
    margin = float(policy.disposition.get("edge_preserve_margin", 0.06))
    min_edge_n = float(policy.disposition.get("min_edge_effective_n", 4.0))
    if not ctx.edge_is_sparse or ctx.is_ood:
        return False, ()
    if ctx.drift_level not in {DriftLevel.STABLE.value, DriftLevel.EMPTY_WINDOW.value}:
        return False, ()
    noisy_edge = (
        ctx.edge_raw_fail_rate is not None
        and ctx.edge_raw_fail_rate > max(0.20, ctx.edge_prior_fail_rate * 2.0)
    )
    if noisy_edge and ctx.calibrated_defect_prob <= release_max + margin and ctx.eb_ipw_yield_est >= 0.90:
        if ctx.edge_effective_n < min_edge_n and ctx.calibrated_defect_prob > release_max:
            return False, ()
        return True, ("EDGE_SAMPLE_SPARSE_PRESERVED", "CALIBRATED_RISK_LOW")
    return False, ()


def _rule_retest_gray_or_edge(
    ctx: DispositionContext, policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    release_max = float(policy.disposition.get("release_max_prob", 0.18))
    retest_max = float(policy.disposition.get("retest_max_prob", 0.42))
    min_edge_n = float(policy.disposition.get("min_edge_effective_n", 4.0))
    reasons: list[str] = []
    if release_max < ctx.calibrated_defect_prob <= retest_max:
        reasons.append("CALIBRATED_RISK_GRAY")
    if ctx.edge_effective_n < min_edge_n and ctx.edge_raw_fail_rate is not None:
        if ctx.edge_raw_fail_rate > max(0.15, ctx.edge_prior_fail_rate * 1.8):
            reasons.append("EDGE_EFFECTIVE_N_LOW")
    if ctx.drift_level == DriftLevel.WARN.value and ctx.calibrated_defect_prob > release_max * 0.8:
        reasons.append("LOT_DRIFT_WARN")
    return (len(reasons) > 0), tuple(reasons)


def _rule_release_nominal(
    _ctx: DispositionContext, _policy: PolicyBundle
) -> tuple[bool, tuple[str, ...]]:
    return True, ("CALIBRATED_RISK_LOW",)


DEFAULT_RULE_REGISTRY: tuple[tuple[DispositionRuleSpec, RulePredicate], ...] = (
    (
        DispositionRuleSpec(
            rule_id="STOP_CONSECUTIVE_DRIFT",
            priority=10,
            action=DispositionAction.STOP_LOT,
            summary="Stop lot upon sustained drift alerts or severe wafer yield collapse",
        ),
        _rule_stop_consecutive_drift,
    ),
    (
        DispositionRuleSpec(
            rule_id="HOLD_OOD_REJECTION",
            priority=20,
            action=DispositionAction.HOLD_ENGINEERING,
            summary="Block out-of-distribution wafers regardless of raw score",
        ),
        _rule_hold_ood,
    ),
    (
        DispositionRuleSpec(
            rule_id="HOLD_HIGH_DEFECT_RISK",
            priority=30,
            action=DispositionAction.HOLD_ENGINEERING,
            summary="Hold wafer when calibrated defect risk exceeds engineering threshold",
        ),
        _rule_hold_high_risk,
    ),
    (
        DispositionRuleSpec(
            rule_id="PRESERVE_SPARSE_EDGE_RELEASE",
            priority=40,
            action=DispositionAction.RELEASE,
            summary="Preserve yield when noisy sparse edge samples remain safe after shrinkage",
        ),
        _rule_preserve_sparse_edge,
    ),
    (
        DispositionRuleSpec(
            rule_id="RETEST_GRAY_OR_SPARSE_EDGE",
            priority=50,
            action=DispositionAction.RETEST_EDGE,
            summary="Trigger targeted edge retest for gray-zone risk or low edge sample size",
        ),
        _rule_retest_gray_or_edge,
    ),
    (
        DispositionRuleSpec(
            rule_id="RELEASE_NOMINAL",
            priority=100,
            action=DispositionAction.RELEASE,
            summary="Release wafer when calibrated risk and lot stability are nominal",
        ),
        _rule_release_nominal,
    ),
)


class LotDispositionArbiter:
    """Evaluates priority-ordered disposition rules and persists idempotent decision snapshots."""

    def __init__(
        self,
        policy_store: FabPolicyWalStore | None = None,
        rules: Sequence[tuple[DispositionRuleSpec, RulePredicate]] = DEFAULT_RULE_REGISTRY,
    ) -> None:
        self._store = policy_store
        # Explicitly sort by (priority, rule_id) so registration order never changes outcomes
        self._rules = tuple(sorted(rules, key=lambda pair: (pair[0].priority, pair[0].rule_id)))

    def list_rules(self) -> list[DispositionRuleSpec]:
        return [spec for spec, _ in self._rules]

    def build_context(
        self,
        lot_id: str,
        wafer_id: str,
        event_ts: float,
        payload_digest: str,
        is_late: bool,
        yield_corr: WaferYieldCorrection,
        calib_result: WaferCalibrationResult,
        drift_report: LotDriftReport,
        policy: PolicyBundle,
    ) -> DispositionContext:
        edge_est = yield_corr.ring_estimates["edge_bevel"]
        upstream_reasons = list(yield_corr.reason_codes)
        upstream_reasons.extend(calib_result.ood_reasons)
        upstream_reasons.extend(drift_report.degenerate_flags)
        if is_late:
            upstream_reasons.append("LATE_WAFER_ACCEPTED")
        return DispositionContext(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=float(event_ts),
            payload_digest=payload_digest,
            is_late=is_late,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            calibrated_defect_prob=calib_result.calibrated_defect_prob,
            raw_yield_est=yield_corr.raw_yield_est,
            ipw_yield_est=yield_corr.ipw_yield_est,
            eb_ipw_yield_est=yield_corr.eb_ipw_yield_est,
            total_decided_dies=yield_corr.total_decided_dies,
            edge_effective_n=yield_corr.edge_effective_n,
            edge_is_sparse=edge_est.is_sparse,
            edge_raw_fail_rate=edge_est.raw_fail_rate,
            edge_prior_fail_rate=edge_est.prior_fail_rate,
            is_ood=calib_result.is_ood,
            ood_reasons=calib_result.ood_reasons,
            drift_level=drift_report.drift_level.value,
            consecutive_alerts=drift_report.consecutive_alerts,
            upstream_reasons=tuple(sorted(set(upstream_reasons))),
        )

    def arbitrate(
        self,
        lot_id: str,
        wafer_id: str,
        event_ts: float,
        payload_digest: str,
        is_late: bool,
        yield_corr: WaferYieldCorrection,
        calib_result: WaferCalibrationResult,
        drift_report: LotDriftReport,
        policy: PolicyBundle,
        persist: bool = True,
    ) -> DispositionDecision:
        ctx = self.build_context(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=event_ts,
            payload_digest=payload_digest,
            is_late=is_late,
            yield_corr=yield_corr,
            calib_result=calib_result,
            drift_report=drift_report,
            policy=policy,
        )
        matched_spec: DispositionRuleSpec | None = None
        matched_reasons: tuple[str, ...] = ()
        triggered: list[str] = []
        for spec, predicate in self._rules:
            hit, reasons = predicate(ctx, policy)
            if hit:
                triggered.append(spec.rule_id)
                if matched_spec is None:
                    matched_spec = spec
                    matched_reasons = reasons

        if matched_spec is None:
            matched_spec = DispositionRuleSpec(
                rule_id="RELEASE_FALLBACK",
                priority=999,
                action=DispositionAction.RELEASE,
                summary="Fallback nominal release",
            )

        all_reasons = tuple(sorted(set(ctx.upstream_reasons) | set(matched_reasons)))
        idem_key = compute_decision_idempotency_key(
            lot_id=lot_id,
            wafer_id=wafer_id,
            payload_digest=payload_digest,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
        )
        evidence = {
            "matched_rule_id": matched_spec.rule_id,
            "all_triggered_rules": triggered,
            "dominant_mode": calib_result.dominant_mode.value,
            "raw_logit": round(calib_result.raw_logit, 6),
            "ood_score": round(calib_result.ood_score, 6),
            "eb_ipw_yield_est": round(yield_corr.eb_ipw_yield_est, 6),
            "yield_bias_delta": round(yield_corr.yield_bias_delta, 6),
            "edge_effective_n": round(yield_corr.edge_effective_n, 4),
            "psi_score": round(drift_report.psi_score, 6),
            "yield_drop": round(drift_report.yield_drop, 6),
            "consecutive_alerts": drift_report.consecutive_alerts,
            "is_late": is_late,
        }

        persisted_new = False
        if persist and self._store is not None:
            snap = DecisionSnapshot(
                idempotency_key=idem_key,
                lot_id=lot_id,
                wafer_id=wafer_id,
                event_ts=float(event_ts),
                policy_version=policy.version,
                policy_hash=policy.policy_hash,
                action=matched_spec.action.value,
                calibrated_defect_prob=calib_result.calibrated_defect_prob,
                ipw_yield_est=yield_corr.ipw_yield_est,
                raw_yield_est=yield_corr.raw_yield_est,
                drift_level=drift_report.drift_level.value,
                is_ood=calib_result.is_ood,
                reason_codes=all_reasons,
                evidence=evidence,
                retracted=False,
                created_ts=time.time(),
            )
            _, persisted_new = self._store.record_decision_snapshot(snap)

        return DispositionDecision(
            lot_id=lot_id,
            wafer_id=wafer_id,
            event_ts=float(event_ts),
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            idempotency_key=idem_key,
            action=matched_spec.action,
            calibrated_defect_prob=calib_result.calibrated_defect_prob,
            raw_yield_est=yield_corr.raw_yield_est,
            ipw_yield_est=yield_corr.ipw_yield_est,
            eb_ipw_yield_est=yield_corr.eb_ipw_yield_est,
            drift_level=drift_report.drift_level.value,
            is_ood=calib_result.is_ood,
            matched_rule_id=matched_spec.rule_id,
            all_triggered_rules=tuple(triggered),
            reason_codes=all_reasons,
            evidence=evidence,
            persisted_new=persisted_new,
        )
