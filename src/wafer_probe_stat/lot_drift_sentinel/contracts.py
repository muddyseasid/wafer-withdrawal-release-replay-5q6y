"""Contracts for sliding-window lot spatial drift monitoring and causal replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DriftLevel(str, Enum):
    EMPTY_WINDOW = "EMPTY_WINDOW"
    STABLE = "STABLE"
    WARN = "WARN"
    ALERT = "ALERT"


@dataclass(frozen=True)
class WaferDriftEntry:
    wafer_id: str
    event_ts: float
    eb_ipw_yield: float
    raw_yield: float
    mean_composite_z: float
    ring_fail_rates: dict[str, float]
    site_head_id: str
    calibrated_defect_prob: float
    policy_version: int
    policy_hash: str
    all_pass: bool = False
    all_fail: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "eb_ipw_yield": self.eb_ipw_yield,
            "raw_yield": self.raw_yield,
            "mean_composite_z": self.mean_composite_z,
            "ring_fail_rates": dict(self.ring_fail_rates),
            "site_head_id": self.site_head_id,
            "calibrated_defect_prob": self.calibrated_defect_prob,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "all_pass": self.all_pass,
            "all_fail": self.all_fail,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WaferDriftEntry:
        return cls(
            wafer_id=str(raw["wafer_id"]),
            event_ts=float(raw["event_ts"]),
            eb_ipw_yield=float(raw["eb_ipw_yield"]),
            raw_yield=float(raw["raw_yield"]),
            mean_composite_z=float(raw["mean_composite_z"]),
            ring_fail_rates={k: float(v) for k, v in raw["ring_fail_rates"].items()},
            site_head_id=str(raw["site_head_id"]),
            calibrated_defect_prob=float(raw["calibrated_defect_prob"]),
            policy_version=int(raw["policy_version"]),
            policy_hash=str(raw["policy_hash"]),
            all_pass=bool(raw.get("all_pass", False)),
            all_fail=bool(raw.get("all_fail", False)),
        )


@dataclass(frozen=True)
class LotDriftReport:
    lot_id: str
    policy_version: int
    policy_hash: str
    as_of_ts: float
    window_size: int
    drift_level: DriftLevel
    psi_score: float
    js_divergence: float
    yield_drop: float
    mean_window_yield: float
    baseline_yield: float
    consecutive_alerts: int
    aligned_site_divergence: float
    degenerate_flags: tuple[str, ...] = field(default_factory=tuple)
    included_wafer_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "as_of_ts": self.as_of_ts,
            "window_size": self.window_size,
            "drift_level": self.drift_level.value,
            "psi_score": round(self.psi_score, 6),
            "js_divergence": round(self.js_divergence, 6),
            "yield_drop": round(self.yield_drop, 6),
            "mean_window_yield": round(self.mean_window_yield, 6),
            "baseline_yield": round(self.baseline_yield, 6),
            "consecutive_alerts": self.consecutive_alerts,
            "aligned_site_divergence": round(self.aligned_site_divergence, 6),
            "degenerate_flags": list(self.degenerate_flags),
            "included_wafer_ids": list(self.included_wafer_ids),
        }
