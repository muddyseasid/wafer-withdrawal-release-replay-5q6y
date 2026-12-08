"""Contracts for spatial blindspot propensity debiasing and sparse-ring shrinkage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RingDebiasEstimate:
    ring: str
    population_dies: int
    sampled_decided_dies: int
    passed_dies: int
    failed_dies: int
    missing_dies: int
    stuck_dies: int
    raw_fail_rate: float | None
    shrunk_fail_rate: float
    prior_fail_rate: float
    shrinkage_weight: float
    planned_propensity: float
    effective_propensity: float
    mean_ipw_weight: float
    effective_n: float
    is_sparse: bool
    propensity_clipped: bool

    @property
    def shrunk_yield(self) -> float:
        return max(0.0, min(1.0, 1.0 - self.shrunk_fail_rate))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring": self.ring,
            "population_dies": self.population_dies,
            "sampled_decided_dies": self.sampled_decided_dies,
            "passed_dies": self.passed_dies,
            "failed_dies": self.failed_dies,
            "missing_dies": self.missing_dies,
            "stuck_dies": self.stuck_dies,
            "raw_fail_rate": None if self.raw_fail_rate is None else round(self.raw_fail_rate, 6),
            "shrunk_fail_rate": round(self.shrunk_fail_rate, 6),
            "prior_fail_rate": round(self.prior_fail_rate, 6),
            "shrinkage_weight": round(self.shrinkage_weight, 6),
            "planned_propensity": round(self.planned_propensity, 6),
            "effective_propensity": round(self.effective_propensity, 6),
            "mean_ipw_weight": round(self.mean_ipw_weight, 6),
            "effective_n": round(self.effective_n, 4),
            "is_sparse": self.is_sparse,
            "propensity_clipped": self.propensity_clipped,
        }


@dataclass(frozen=True)
class WaferYieldCorrection:
    lot_id: str
    wafer_id: str
    policy_version: int
    policy_hash: str
    raw_yield_est: float
    ipw_yield_est: float
    eb_ipw_yield_est: float
    raw_fail_rate: float
    ipw_fail_rate: float
    eb_ipw_fail_rate: float
    yield_bias_delta: float
    total_effective_n: float
    edge_effective_n: float
    ring_coverage_ratio: float
    total_decided_dies: int
    total_missing_dies: int
    total_stuck_dies: int
    ring_estimates: dict[str, RingDebiasEstimate] = field(default_factory=dict)
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "raw_yield_est": round(self.raw_yield_est, 6),
            "ipw_yield_est": round(self.ipw_yield_est, 6),
            "eb_ipw_yield_est": round(self.eb_ipw_yield_est, 6),
            "raw_fail_rate": round(self.raw_fail_rate, 6),
            "ipw_fail_rate": round(self.ipw_fail_rate, 6),
            "eb_ipw_fail_rate": round(self.eb_ipw_fail_rate, 6),
            "yield_bias_delta": round(self.yield_bias_delta, 6),
            "total_effective_n": round(self.total_effective_n, 4),
            "edge_effective_n": round(self.edge_effective_n, 4),
            "ring_coverage_ratio": round(self.ring_coverage_ratio, 6),
            "total_decided_dies": self.total_decided_dies,
            "total_missing_dies": self.total_missing_dies,
            "total_stuck_dies": self.total_stuck_dies,
            "reason_codes": list(self.reason_codes),
            "rings": {k: v.to_dict() for k, v in sorted(self.ring_estimates.items())},
        }
