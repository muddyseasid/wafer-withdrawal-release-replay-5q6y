"""Contracts for single-pass streaming ring moments, covariances, and site/cluster alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class ChannelMoments:
    channel: str
    count: int
    anchor: float
    shifted_mean: float
    m2: float
    min_value: float | None = None
    max_value: float | None = None

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + self.shifted_mean

    @property
    def population_variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def sample_std(self) -> float:
        return math.sqrt(self.sample_variance)

    @property
    def population_std(self) -> float:
        return math.sqrt(self.population_variance)

    def safe_std(self, eps: float = 1e-12, sample: bool = True) -> float:
        var = self.sample_variance if sample else self.population_variance
        return math.sqrt(max(0.0, var) + max(0.0, eps))

    def is_constant(self, tol: float = 1e-12) -> bool:
        return self.count > 0 and self.population_variance <= tol

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "mean": self.mean,
            "sample_variance": self.sample_variance,
            "population_variance": self.population_variance,
            "sample_std": self.sample_std,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "is_constant": self.is_constant(),
        }


@dataclass(frozen=True, slots=True)
class BivariateMoments:
    channel_x: str
    channel_y: str
    count: int
    anchor_x: float
    anchor_y: float
    shifted_mean_x: float
    shifted_mean_y: float
    m2_x: float
    m2_y: float
    co_moment: float

    @property
    def sample_covariance(self) -> float:
        if self.count < 2:
            return 0.0
        return self.co_moment / (self.count - 1)

    @property
    def pearson_r(self) -> float:
        if self.count < 2:
            return 0.0
        denom = math.sqrt(max(0.0, self.m2_x) * max(0.0, self.m2_y))
        if denom <= 1e-15:
            return 0.0
        r = self.co_moment / denom
        return max(-1.0, min(1.0, r))

    @property
    def is_degenerate(self) -> bool:
        return self.count < 2 or self.m2_x <= 1e-15 or self.m2_y <= 1e-15

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_x": self.channel_x,
            "channel_y": self.channel_y,
            "count": self.count,
            "sample_covariance": self.sample_covariance,
            "pearson_r": self.pearson_r,
            "is_degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class RingMomentSummary:
    ring: str
    observed_dies: int
    passed_dies: int
    failed_dies: int
    missing_dies: int
    stuck_dies: int
    channel_moments: dict[str, ChannelMoments] = field(default_factory=dict)
    covariances: dict[str, BivariateMoments] = field(default_factory=dict)

    @property
    def raw_yield(self) -> float | None:
        decided = self.passed_dies + self.failed_dies
        if decided == 0:
            return None
        return self.passed_dies / decided

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring": self.ring,
            "observed_dies": self.observed_dies,
            "passed_dies": self.passed_dies,
            "failed_dies": self.failed_dies,
            "missing_dies": self.missing_dies,
            "stuck_dies": self.stuck_dies,
            "raw_yield": self.raw_yield,
            "channels": {k: v.to_dict() for k, v in sorted(self.channel_moments.items())},
            "covariances": {k: v.to_dict() for k, v in sorted(self.covariances.items())},
        }


@dataclass(frozen=True)
class WaferMomentReport:
    lot_id: str
    wafer_id: str
    ring_summaries: dict[str, RingMomentSummary]
    overall_channels: dict[str, ChannelMoments]
    overall_covariances: dict[str, BivariateMoments]
    constant_channels: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "constant_channels": list(self.constant_channels),
            "overall_channels": {
                k: v.to_dict() for k, v in sorted(self.overall_channels.items())
            },
            "overall_covariances": {
                k: v.to_dict() for k, v in sorted(self.overall_covariances.items())
            },
            "rings": {k: v.to_dict() for k, v in sorted(self.ring_summaries.items())},
        }


@dataclass(frozen=True)
class ClusterAlignmentResult:
    mapping: dict[int, int]
    matched_count: int
    total_count: int
    accuracy: float
    total_cost: float
