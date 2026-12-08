"""Contracts for causal withdrawal replay, provisional hold planning, and release manifests."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ReplayOutcome(str, Enum):
    """What happened to a single wafer during a causal replay pass."""

    UNCHANGED = "UNCHANGED"
    REJUDGED = "REJUDGED"
    SKIPPED_VERSION_MISMATCH = "SKIPPED_VERSION_MISMATCH"
    ALREADY_PROCESSED = "ALREADY_PROCESSED"


@dataclass(frozen=True)
class WaferReplayResult:
    wafer_id: str
    event_ts: float
    policy_version: int
    old_action: str | None
    new_action: str
    old_drift_level: str | None
    new_drift_level: str
    old_defect_prob: float | None
    new_defect_prob: float
    changed: bool
    outcome: ReplayOutcome
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "old_action": self.old_action,
            "new_action": self.new_action,
            "old_drift_level": self.old_drift_level,
            "new_drift_level": self.new_drift_level,
            "old_defect_prob": None if self.old_defect_prob is None else round(self.old_defect_prob, 6),
            "new_defect_prob": round(self.new_defect_prob, 6),
            "changed": self.changed,
            "outcome": self.outcome.value,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class HoldPlan:
    """Which downstream wafers to provisionally hold while a replay is in flight.

    Only wafers that *would otherwise be releasable* are candidates for a
    provisional hold; engineering holds / stops / retests already cannot leave
    the station and therefore never consume hold quota.
    """

    job_id: str
    lot_id: str
    recalculate_from_ts: float
    hold_quota: int
    held_wafer_ids: tuple[str, ...]
    releasable_pending_wafer_ids: tuple[str, ...]
    non_shipping_wafer_ids: tuple[str, ...]
    untouched_wafer_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "lot_id": self.lot_id,
            "recalculate_from_ts": self.recalculate_from_ts,
            "hold_quota": self.hold_quota,
            "held_wafer_ids": list(self.held_wafer_ids),
            "releasable_pending_wafer_ids": list(self.releasable_pending_wafer_ids),
            "non_shipping_wafer_ids": list(self.non_shipping_wafer_ids),
            "untouched_wafer_ids": list(self.untouched_wafer_ids),
        }


@dataclass(frozen=True)
class ReplayRunReport:
    job_id: str
    lot_id: str
    withdrawn_wafer_id: str
    policy_version: int
    policy_hash: str
    status: str
    resumed: bool
    recalculate_from_ts: float
    processed_in_pass: int
    total_processed: int
    affected_candidate_count: int
    changed_count: int
    unchanged_count: int
    skipped_version_mismatch_count: int
    hold_plan: HoldPlan
    results: tuple[WaferReplayResult, ...] = field(default_factory=tuple)
    completed: bool = False
    result_detail_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "lot_id": self.lot_id,
            "withdrawn_wafer_id": self.withdrawn_wafer_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "status": self.status,
            "resumed": self.resumed,
            "recalculate_from_ts": self.recalculate_from_ts,
            "processed_in_pass": self.processed_in_pass,
            "total_processed": self.total_processed,
            "affected_candidate_count": self.affected_candidate_count,
            "changed_count": self.changed_count,
            "unchanged_count": self.unchanged_count,
            "skipped_version_mismatch_count": self.skipped_version_mismatch_count,
            "completed": self.completed,
            "result_detail_truncated": self.result_detail_truncated,
            "hold_plan": self.hold_plan.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True)
class ReleaseManifestEntry:
    wafer_id: str
    event_ts: float
    action: str
    policy_version: int
    policy_hash: str
    drift_level: str
    calibrated_defect_prob: float
    gate_status: str
    provisional: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "action": self.action,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "drift_level": self.drift_level,
            "calibrated_defect_prob": round(self.calibrated_defect_prob, 6),
            "gate_status": self.gate_status,
            "provisional": self.provisional,
        }


@dataclass(frozen=True)
class ReleaseManifest:
    """Wafers that may still leave the station after a withdrawal/replay."""

    lot_id: str
    policy_version: int
    policy_hash: str
    withdrawn_wafer_ids: tuple[str, ...]
    held_wafer_ids: tuple[str, ...]
    entries: tuple[ReleaseManifestEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "releasable_count": len(self.entries),
            "withdrawn_wafer_ids": list(self.withdrawn_wafer_ids),
            "held_wafer_ids": list(self.held_wafer_ids),
            "entries": [e.to_dict() for e in self.entries],
        }
