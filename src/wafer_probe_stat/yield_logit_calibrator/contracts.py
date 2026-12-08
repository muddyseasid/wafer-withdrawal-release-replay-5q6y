"""Contracts for overflow-safe yield risk calibration and out-of-distribution rejection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FailureModeClass(str, Enum):
    PASS_NOMINAL = "PASS_NOMINAL"
    EDGE_ROLLOFF = "EDGE_ROLLOFF"
    RING_EXCURSION = "RING_EXCURSION"
    SYSTEMATIC_SHIFT = "SYSTEMATIC_SHIFT"
    RANDOM_DEFECT = "RANDOM_DEFECT"


@dataclass(frozen=True)
class MonotoneBin:
    upper: float
    value: float

    def to_dict(self) -> dict[str, float]:
        return {"upper": float(self.upper), "value": float(self.value)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MonotoneBin:
        return cls(upper=float(raw["upper"]), value=float(raw["value"]))


@dataclass(frozen=True)
class CalibrationFitReport:
    sample_count: int
    fitted_temperature: float
    fitted_intercept: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    monotone_bins: tuple[MonotoneBin, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "fitted_temperature": round(self.fitted_temperature, 6),
            "fitted_intercept": round(self.fitted_intercept, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "monotone_bins": [b.to_dict() for b in self.monotone_bins],
        }


@dataclass(frozen=True)
class WaferCalibrationResult:
    lot_id: str
    wafer_id: str
    policy_version: int
    policy_hash: str
    raw_logit: float
    raw_prob: float
    temp_scaled_prob: float
    calibrated_defect_prob: float
    mode_logits: dict[str, float]
    mode_probs: dict[str, float]
    dominant_mode: FailureModeClass
    free_energy: float
    ood_score: float
    is_ood: bool
    ood_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "raw_logit": round(self.raw_logit, 6),
            "raw_prob": round(self.raw_prob, 6),
            "temp_scaled_prob": round(self.temp_scaled_prob, 6),
            "calibrated_defect_prob": round(self.calibrated_defect_prob, 6),
            "dominant_mode": self.dominant_mode.value,
            "mode_probs": {k: round(v, 6) for k, v in sorted(self.mode_probs.items())},
            "free_energy": round(self.free_energy, 6),
            "ood_score": round(self.ood_score, 6),
            "is_ood": self.is_ood,
            "ood_reasons": list(self.ood_reasons),
        }
