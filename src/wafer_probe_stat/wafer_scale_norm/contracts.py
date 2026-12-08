"""Contracts for radial ring scale normalization, clipping, and affine invariance checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class NormalizedDieVector:
    die_id: str
    ring: str
    z_scores: dict[str, float]
    raw_bounded_z: dict[str, float]
    clipped_channels: tuple[str, ...]
    constant_channels: tuple[str, ...]
    composite_score: float
    energy_distance: float
    policy_version: int
    policy_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "die_id": self.die_id,
            "ring": self.ring,
            "z_scores": {k: round(v, 6) for k, v in sorted(self.z_scores.items())},
            "clipped_channels": list(self.clipped_channels),
            "constant_channels": list(self.constant_channels),
            "composite_score": round(self.composite_score, 6),
            "energy_distance": round(self.energy_distance, 6),
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
        }


@dataclass(frozen=True)
class RingNormalizationSummary:
    ring: str
    sample_count: int
    mean_abs_z: float
    max_abs_z: float
    mean_composite_score: float
    clipped_count: int
    constant_channels: tuple[str, ...]
    channel_mean_z: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring": self.ring,
            "sample_count": self.sample_count,
            "mean_abs_z": round(self.mean_abs_z, 6),
            "max_abs_z": round(self.max_abs_z, 6),
            "mean_composite_score": round(self.mean_composite_score, 6),
            "clipped_count": self.clipped_count,
            "constant_channels": list(self.constant_channels),
            "channel_mean_z": {k: round(v, 6) for k, v in sorted(self.channel_mean_z.items())},
        }


@dataclass(frozen=True)
class WaferNormalizationResult:
    lot_id: str
    wafer_id: str
    policy_version: int
    policy_hash: str
    die_vectors: tuple[NormalizedDieVector, ...]
    ring_summaries: dict[str, RingNormalizationSummary]
    wafer_max_abs_z: float
    wafer_max_raw_z: float
    wafer_mean_energy: float
    wafer_composite_score: float
    clipped_ratio: float
    constant_channels: tuple[str, ...]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "normalized_dies": len(self.die_vectors),
            "wafer_max_abs_z": round(self.wafer_max_abs_z, 6),
            "wafer_max_raw_z": round(self.wafer_max_raw_z, 6),
            "wafer_mean_energy": round(self.wafer_mean_energy, 6),
            "wafer_composite_score": round(self.wafer_composite_score, 6),
            "clipped_ratio": round(self.clipped_ratio, 6),
            "constant_channels": list(self.constant_channels),
            "cache_hit": self.cache_hit,
            "ring_summaries": {k: v.to_dict() for k, v in sorted(self.ring_summaries.items())},
        }


@dataclass(frozen=True)
class AffineInvarianceReport:
    channel: str
    scale_factor: float
    shift_offset: float
    checked_dies: int
    max_z_diff: float
    max_composite_diff: float
    is_invariant: bool
