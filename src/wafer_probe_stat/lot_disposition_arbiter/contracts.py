"""Contracts for wafer-level disposition arbitration and multi-objective trade-off rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DispositionAction(str, Enum):
    RELEASE = "RELEASE"
    RETEST_EDGE = "RETEST_EDGE"
    HOLD_ENGINEERING = "HOLD_ENGINEERING"
    STOP_LOT = "STOP_LOT"


@dataclass(frozen=True)
class DispositionRuleSpec:
    rule_id: str
    priority: int
    action: DispositionAction
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority": self.priority,
            "action": self.action.value,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class DispositionContext:
    lot_id: str
    wafer_id: str
    event_ts: float
    payload_digest: str
    is_late: bool
    policy_version: int
    policy_hash: str
    calibrated_defect_prob: float
    raw_yield_est: float
    ipw_yield_est: float
    eb_ipw_yield_est: float
    total_decided_dies: int
    edge_effective_n: float
    edge_is_sparse: bool
    edge_raw_fail_rate: float | None
    edge_prior_fail_rate: float
    is_ood: bool
    ood_reasons: tuple[str, ...]
    drift_level: str
    consecutive_alerts: int
    upstream_reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DispositionDecision:
    lot_id: str
    wafer_id: str
    event_ts: float
    policy_version: int
    policy_hash: str
    idempotency_key: str
    action: DispositionAction
    calibrated_defect_prob: float
    raw_yield_est: float
    ipw_yield_est: float
    eb_ipw_yield_est: float
    drift_level: str
    is_ood: bool
    matched_rule_id: str
    all_triggered_rules: tuple[str, ...]
    reason_codes: tuple[str, ...]
    evidence: dict[str, Any]
    persisted_new: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "idempotency_key": self.idempotency_key,
            "action": self.action.value,
            "calibrated_defect_prob": round(self.calibrated_defect_prob, 6),
            "raw_yield_est": round(self.raw_yield_est, 6),
            "ipw_yield_est": round(self.ipw_yield_est, 6),
            "eb_ipw_yield_est": round(self.eb_ipw_yield_est, 6),
            "drift_level": self.drift_level,
            "is_ood": self.is_ood,
            "matched_rule_id": self.matched_rule_id,
            "all_triggered_rules": list(self.all_triggered_rules),
            "reason_codes": list(self.reason_codes),
            "evidence": dict(self.evidence),
            "persisted_new": self.persisted_new,
        }
