"""Persistent SQLite WAL policy versioning and decision ledger contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any


class PolicyStatus(str, Enum):
    ACTIVE = "ACTIVE"
    CANARY = "CANARY"
    SUPERSEDED = "SUPERSEDED"
    ROLLED_BACK = "ROLLED_BACK"


class PolicyVersionConflictError(RuntimeError):
    """Raised when optimistic concurrency version check fails."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"VERSION_CONFLICT: expected version {expected_version}, active is {actual_version}"
        )


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version does not exist."""


@dataclass(frozen=True)
class ChannelBaseline:
    center: float
    scale: float
    weight: float

    def to_dict(self) -> dict[str, float]:
        return {"center": float(self.center), "scale": float(self.scale), "weight": float(self.weight)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChannelBaseline:
        scale = float(raw["scale"])
        if scale < 0.0:
            raise ValueError("Channel baseline scale must be non-negative")
        return cls(
            center=float(raw["center"]),
            scale=scale,
            weight=float(raw.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class RingPolicySpec:
    ring: str
    population_dies: int
    planned_propensity: float
    prior_fail_rate: float
    shrinkage_strength: float
    channel_baselines: dict[str, ChannelBaseline]

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_dies": int(self.population_dies),
            "planned_propensity": float(self.planned_propensity),
            "prior_fail_rate": float(self.prior_fail_rate),
            "shrinkage_strength": float(self.shrinkage_strength),
            "channel_baselines": {
                name: spec.to_dict() for name, spec in sorted(self.channel_baselines.items())
            },
        }

    @classmethod
    def from_dict(cls, ring: str, raw: dict[str, Any]) -> RingPolicySpec:
        baselines = {
            ch: ChannelBaseline.from_dict(cfg)
            for ch, cfg in raw["channel_baselines"].items()
        }
        return cls(
            ring=ring,
            population_dies=int(raw["population_dies"]),
            planned_propensity=float(raw["planned_propensity"]),
            prior_fail_rate=float(raw["prior_fail_rate"]),
            shrinkage_strength=float(raw["shrinkage_strength"]),
            channel_baselines=baselines,
        )


@dataclass(frozen=True)
class PolicyBundle:
    version: int
    policy_name: str
    recipe_id: str
    status: PolicyStatus
    policy_hash: str
    parent_version: int | None
    effective_from_ts: float
    max_lateness_sec: int
    ring_specs: dict[str, RingPolicySpec]
    normalization: dict[str, float]
    calibration: dict[str, Any]
    drift: dict[str, Any]
    disposition: dict[str, float]

    def payload_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "recipe_id": self.recipe_id,
            "max_lateness_sec": int(self.max_lateness_sec),
            "ring_specs": {
                ring: spec.to_dict() for ring, spec in sorted(self.ring_specs.items())
            },
            "normalization": dict(self.normalization),
            "calibration": dict(self.calibration),
            "drift": dict(self.drift),
            "disposition": dict(self.disposition),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.payload_dict()
        data.update(
            {
                "version": self.version,
                "status": self.status.value,
                "policy_hash": self.policy_hash,
                "parent_version": self.parent_version,
                "effective_from_ts": self.effective_from_ts,
            }
        )
        return data

    @staticmethod
    def compute_payload_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    @classmethod
    def from_payload(
        cls,
        version: int,
        status: PolicyStatus,
        parent_version: int | None,
        effective_from_ts: float,
        payload: dict[str, Any],
        policy_hash: str | None = None,
    ) -> PolicyBundle:
        ring_specs = {
            ring: RingPolicySpec.from_dict(ring, cfg)
            for ring, cfg in payload["ring_specs"].items()
        }
        canonical_payload = {
            "policy_name": str(payload["policy_name"]),
            "recipe_id": str(payload["recipe_id"]),
            "max_lateness_sec": int(payload.get("max_lateness_sec", 900)),
            "ring_specs": {r: s.to_dict() for r, s in sorted(ring_specs.items())},
            "normalization": {k: float(v) for k, v in payload["normalization"].items()},
            "calibration": dict(payload["calibration"]),
            "drift": dict(payload["drift"]),
            "disposition": {k: float(v) for k, v in payload["disposition"].items()},
        }
        digest = policy_hash or cls.compute_payload_hash(canonical_payload)
        return cls(
            version=version,
            policy_name=canonical_payload["policy_name"],
            recipe_id=canonical_payload["recipe_id"],
            status=status,
            policy_hash=digest,
            parent_version=parent_version,
            effective_from_ts=float(effective_from_ts),
            max_lateness_sec=canonical_payload["max_lateness_sec"],
            ring_specs=ring_specs,
            normalization=canonical_payload["normalization"],
            calibration=canonical_payload["calibration"],
            drift=canonical_payload["drift"],
            disposition=canonical_payload["disposition"],
        )


@dataclass(frozen=True)
class DecisionSnapshot:
    idempotency_key: str
    lot_id: str
    wafer_id: str
    event_ts: float
    policy_version: int
    policy_hash: str
    action: str
    calibrated_defect_prob: float
    ipw_yield_est: float
    raw_yield_est: float
    drift_level: str
    is_ood: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    evidence: dict[str, Any] = field(default_factory=dict)
    retracted: bool = False
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "action": self.action,
            "calibrated_defect_prob": round(self.calibrated_defect_prob, 6),
            "ipw_yield_est": round(self.ipw_yield_est, 6),
            "raw_yield_est": round(self.raw_yield_est, 6),
            "drift_level": self.drift_level,
            "is_ood": self.is_ood,
            "reason_codes": list(self.reason_codes),
            "evidence": dict(self.evidence),
            "retracted": self.retracted,
            "created_ts": self.created_ts,
        }


class ReplayJobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"


class WaferGateStatus(str, Enum):
    """Gate state of a wafer while a causal replay job is in flight."""

    RELEASABLE = "RELEASABLE"
    PROVISIONAL_HOLD = "PROVISIONAL_HOLD"
    FINALIZED = "FINALIZED"
    SKIPPED_VERSION_MISMATCH = "SKIPPED_VERSION_MISMATCH"


@dataclass(frozen=True)
class DriftCheckpoint:
    lot_id: str
    policy_version: int
    policy_hash: str
    last_event_ts: float
    window_count: int
    consecutive_alerts: int
    state: dict[str, Any]
    updated_ts: float


@dataclass(frozen=True)
class WaferFeatureSnapshot:
    """Deterministic per-wafer features captured at first evaluation.

    These are the exact inputs the drift sentinel and disposition arbiter need,
    so a causal replay can rebuild verdicts without re-parsing any raw die stream.
    """

    lot_id: str
    wafer_id: str
    event_ts: float
    site_head_id: str
    payload_digest: str
    is_late: bool
    policy_version: int
    policy_hash: str
    eb_ipw_yield: float
    raw_yield: float
    mean_composite_z: float
    ring_fail_rates: dict[str, float]
    calibrated_defect_prob: float
    raw_yield_est: float
    ipw_yield_est: float
    total_decided_dies: int
    edge_effective_n: float
    edge_is_sparse: bool
    edge_raw_fail_rate: float | None
    edge_prior_fail_rate: float
    is_ood: bool
    ood_reasons: tuple[str, ...]
    all_pass: bool
    all_fail: bool
    upstream_reasons: tuple[str, ...] = field(default_factory=tuple)
    created_ts: float = 0.0

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "site_head_id": self.site_head_id,
            "payload_digest": self.payload_digest,
            "is_late": self.is_late,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "eb_ipw_yield": self.eb_ipw_yield,
            "raw_yield": self.raw_yield,
            "mean_composite_z": self.mean_composite_z,
            "ring_fail_rates": dict(self.ring_fail_rates),
            "calibrated_defect_prob": self.calibrated_defect_prob,
            "raw_yield_est": self.raw_yield_est,
            "ipw_yield_est": self.ipw_yield_est,
            "total_decided_dies": self.total_decided_dies,
            "edge_effective_n": self.edge_effective_n,
            "edge_is_sparse": self.edge_is_sparse,
            "edge_raw_fail_rate": self.edge_raw_fail_rate,
            "edge_prior_fail_rate": self.edge_prior_fail_rate,
            "is_ood": self.is_ood,
            "ood_reasons": list(self.ood_reasons),
            "all_pass": self.all_pass,
            "all_fail": self.all_fail,
            "upstream_reasons": list(self.upstream_reasons),
            "created_ts": self.created_ts,
        }

    @classmethod
    def from_state_dict(cls, raw: dict[str, Any]) -> "WaferFeatureSnapshot":
        return cls(
            lot_id=str(raw["lot_id"]),
            wafer_id=str(raw["wafer_id"]),
            event_ts=float(raw["event_ts"]),
            site_head_id=str(raw["site_head_id"]),
            payload_digest=str(raw["payload_digest"]),
            is_late=bool(raw.get("is_late", False)),
            policy_version=int(raw["policy_version"]),
            policy_hash=str(raw["policy_hash"]),
            eb_ipw_yield=float(raw["eb_ipw_yield"]),
            raw_yield=float(raw["raw_yield"]),
            mean_composite_z=float(raw["mean_composite_z"]),
            ring_fail_rates={k: float(v) for k, v in raw["ring_fail_rates"].items()},
            calibrated_defect_prob=float(raw["calibrated_defect_prob"]),
            raw_yield_est=float(raw["raw_yield_est"]),
            ipw_yield_est=float(raw["ipw_yield_est"]),
            total_decided_dies=int(raw["total_decided_dies"]),
            edge_effective_n=float(raw["edge_effective_n"]),
            edge_is_sparse=bool(raw["edge_is_sparse"]),
            edge_raw_fail_rate=(
                None if raw.get("edge_raw_fail_rate") is None else float(raw["edge_raw_fail_rate"])
            ),
            edge_prior_fail_rate=float(raw["edge_prior_fail_rate"]),
            is_ood=bool(raw["is_ood"]),
            ood_reasons=tuple(raw.get("ood_reasons", ())),
            all_pass=bool(raw.get("all_pass", False)),
            all_fail=bool(raw.get("all_fail", False)),
            upstream_reasons=tuple(raw.get("upstream_reasons", ())),
            created_ts=float(raw.get("created_ts", 0.0)),
        )


@dataclass(frozen=True)
class ReplayJob:
    """A resumable, idempotent causal replay triggered by a wafer withdrawal."""

    job_id: str
    lot_id: str
    withdrawn_wafer_id: str
    withdrawn_event_ts: float
    policy_version: int
    policy_hash: str
    status: ReplayJobStatus
    recalculate_from_ts: float
    last_processed_ts: float
    processed_wafer_ids: tuple[str, ...]
    held_wafer_ids: tuple[str, ...]
    superseded_decision_count: int
    replay_seq: int
    created_ts: float
    updated_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "lot_id": self.lot_id,
            "withdrawn_wafer_id": self.withdrawn_wafer_id,
            "withdrawn_event_ts": self.withdrawn_event_ts,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "status": self.status.value,
            "recalculate_from_ts": self.recalculate_from_ts,
            "last_processed_ts": self.last_processed_ts,
            "processed_wafer_ids": list(self.processed_wafer_ids),
            "held_wafer_ids": list(self.held_wafer_ids),
            "superseded_decision_count": self.superseded_decision_count,
            "replay_seq": self.replay_seq,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
        }
