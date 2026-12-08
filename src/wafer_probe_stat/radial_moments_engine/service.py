"""Single-pass streaming ring moments, mergeable accumulators, and optimal label alignment."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from wafer_probe_stat.die_stream_ingest.contracts import (
    CANONICAL_CHANNELS,
    VALID_RINGS,
    CleanDieRecord,
    SignalAvailability,
    WaferBatch,
)

from .contracts import (
    BivariateMoments,
    ChannelMoments,
    ClusterAlignmentResult,
    RingMomentSummary,
    WaferMomentReport,
)

DEFAULT_COVARIANCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("vth_mv", "iddq_ua"),
    ("vth_mv", "rds_ohm"),
    ("iddq_ua", "rds_ohm"),
)


class RunningMomentAccumulator:
    """Single-pass offset-anchored univariate accumulator with exact parallel merge."""

    __slots__ = ("channel", "count", "anchor", "shifted_mean", "m2", "min_value", "max_value")

    def __init__(self, channel: str) -> None:
        self.channel = channel
        self.count = 0
        self.anchor = 0.0
        self.shifted_mean = 0.0
        self.m2 = 0.0
        self.min_value: float | None = None
        self.max_value: float | None = None

    def update(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite observation for channel {self.channel}: {x}")
        if self.count == 0:
            self.count = 1
            self.anchor = x
            self.shifted_mean = 0.0
            self.m2 = 0.0
            self.min_value = x
            self.max_value = x
            return
        u = x - self.anchor
        self.count += 1
        delta = u - self.shifted_mean
        self.shifted_mean += delta / self.count
        delta2 = u - self.shifted_mean
        self.m2 += delta * delta2
        if self.min_value is None or x < self.min_value:
            self.min_value = x
        if self.max_value is None or x > self.max_value:
            self.max_value = x

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def snapshot(self) -> ChannelMoments:
        return ChannelMoments(
            channel=self.channel,
            count=self.count,
            anchor=self.anchor,
            shifted_mean=self.shifted_mean,
            m2=max(0.0, self.m2),
            min_value=self.min_value,
            max_value=self.max_value,
        )


def merge_channel_moments(left: ChannelMoments, right: ChannelMoments) -> ChannelMoments:
    if left.channel != right.channel:
        raise ValueError(f"Cannot merge mismatched channels: {left.channel} vs {right.channel}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    anchor = min(left.anchor, right.anchor)
    mu_left = left.shifted_mean + (left.anchor - anchor)
    mu_right = right.shifted_mean + (right.anchor - anchor)
    total = left.count + right.count
    delta = mu_right - mu_left
    combined_shifted = (left.count * mu_left + right.count * mu_right) / total
    combined_m2 = left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total)
    min_val = left.min_value if right.min_value is None else (
        right.min_value if left.min_value is None else min(left.min_value, right.min_value)
    )
    max_val = left.max_value if right.max_value is None else (
        right.max_value if left.max_value is None else max(left.max_value, right.max_value)
    )
    return ChannelMoments(
        channel=left.channel,
        count=total,
        anchor=anchor,
        shifted_mean=combined_shifted,
        m2=max(0.0, combined_m2),
        min_value=min_val,
        max_value=max_val,
    )


class RunningCovarianceAccumulator:
    """Single-pass offset-anchored bivariate accumulator with exact parallel merge."""

    __slots__ = (
        "channel_x",
        "channel_y",
        "count",
        "anchor_x",
        "anchor_y",
        "shifted_mean_x",
        "shifted_mean_y",
        "m2_x",
        "m2_y",
        "co_moment",
    )

    def __init__(self, channel_x: str, channel_y: str) -> None:
        self.channel_x = channel_x
        self.channel_y = channel_y
        self.count = 0
        self.anchor_x = 0.0
        self.anchor_y = 0.0
        self.shifted_mean_x = 0.0
        self.shifted_mean_y = 0.0
        self.m2_x = 0.0
        self.m2_y = 0.0
        self.co_moment = 0.0

    def update(self, x_val: float, y_val: float) -> None:
        x = float(x_val)
        y = float(y_val)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Non-finite observation for bivariate accumulator")
        if self.count == 0:
            self.count = 1
            self.anchor_x = x
            self.anchor_y = y
            return
        ux = x - self.anchor_x
        uy = y - self.anchor_y
        self.count += 1
        dx = ux - self.shifted_mean_x
        self.shifted_mean_x += dx / self.count
        dx2 = ux - self.shifted_mean_x
        dy = uy - self.shifted_mean_y
        self.shifted_mean_y += dy / self.count
        dy2 = uy - self.shifted_mean_y
        self.m2_x += dx * dx2
        self.m2_y += dy * dy2
        self.co_moment += dx * dy2

    def snapshot(self) -> BivariateMoments:
        return BivariateMoments(
            channel_x=self.channel_x,
            channel_y=self.channel_y,
            count=self.count,
            anchor_x=self.anchor_x,
            anchor_y=self.anchor_y,
            shifted_mean_x=self.shifted_mean_x,
            shifted_mean_y=self.shifted_mean_y,
            m2_x=max(0.0, self.m2_x),
            m2_y=max(0.0, self.m2_y),
            co_moment=self.co_moment,
        )


def merge_bivariate_moments(left: BivariateMoments, right: BivariateMoments) -> BivariateMoments:
    if (left.channel_x, left.channel_y) != (right.channel_x, right.channel_y):
        raise ValueError("Cannot merge mismatched channel pairs")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    ax = min(left.anchor_x, right.anchor_x)
    ay = min(left.anchor_y, right.anchor_y)
    mux_l = left.shifted_mean_x + (left.anchor_x - ax)
    mux_r = right.shifted_mean_x + (right.anchor_x - ax)
    muy_l = left.shifted_mean_y + (left.anchor_y - ay)
    muy_r = right.shifted_mean_y + (right.anchor_y - ay)
    total = left.count + right.count
    dx = mux_r - mux_l
    dy = muy_r - muy_l
    scale = (left.count * right.count) / total
    return BivariateMoments(
        channel_x=left.channel_x,
        channel_y=left.channel_y,
        count=total,
        anchor_x=ax,
        anchor_y=ay,
        shifted_mean_x=(left.count * mux_l + right.count * mux_r) / total,
        shifted_mean_y=(left.count * muy_l + right.count * muy_r) / total,
        m2_x=max(0.0, left.m2_x + right.m2_x + dx * dx * scale),
        m2_y=max(0.0, left.m2_y + right.m2_y + dy * dy * scale),
        co_moment=left.co_moment + right.co_moment + dx * dy * scale,
    )


def optimal_bipartite_assignment(cost_matrix: Sequence[Sequence[float]]) -> tuple[list[int], float]:
    """Solve minimum-weight square linear assignment in O(n^3) using pure Python."""
    n = len(cost_matrix)
    if n == 0:
        return [], 0.0
    for row in cost_matrix:
        if len(row) != n:
            raise ValueError("Cost matrix must be square")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = cost_matrix[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(row_i0[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    total_cost = sum(float(cost_matrix[i][assignment[i]]) for i in range(n))
    return assignment, total_cost


def align_cluster_labels(
    reference_labels: Sequence[int], predicted_labels: Sequence[int]
) -> ClusterAlignmentResult:
    """Compute permutation-invariant accuracy between two spatial clusterings."""
    if len(reference_labels) != len(predicted_labels):
        raise ValueError("Reference and predicted label sequences must share length")
    total = len(reference_labels)
    if total == 0:
        return ClusterAlignmentResult(mapping={}, matched_count=0, total_count=0, accuracy=1.0, total_cost=0.0)
    ref_ids = sorted(set(reference_labels))
    pred_ids = sorted(set(predicted_labels))
    dim = max(len(ref_ids), len(pred_ids))
    ref_index = {label: idx for idx, label in enumerate(ref_ids)}
    pred_index = {label: idx for idx, label in enumerate(pred_ids)}
    overlap = [[0 for _ in range(dim)] for _ in range(dim)]
    for ref_val, pred_val in zip(reference_labels, predicted_labels):
        overlap[pred_index[pred_val]][ref_index[ref_val]] += 1
    max_val = max(max(row) for row in overlap)
    cost = [[float(max_val - overlap[r][c]) for c in range(dim)] for r in range(dim)]
    assign, min_cost = optimal_bipartite_assignment(cost)
    matched = 0
    mapping: dict[int, int] = {}
    for p_idx, p_label in enumerate(pred_ids):
        r_idx = assign[p_idx]
        if r_idx < len(ref_ids):
            mapping[p_label] = ref_ids[r_idx]
            matched += overlap[p_idx][r_idx]
    return ClusterAlignmentResult(
        mapping=mapping,
        matched_count=matched,
        total_count=total,
        accuracy=matched / total,
        total_cost=min_cost,
    )


class RadialMomentsEngine:
    """Computes mergeable single-pass ring and wafer electrical statistics."""

    def __init__(
        self,
        channels: Sequence[str] = CANONICAL_CHANNELS,
        covariance_pairs: Sequence[tuple[str, str]] = DEFAULT_COVARIANCE_PAIRS,
    ) -> None:
        self.channels = tuple(channels)
        self.covariance_pairs = tuple(covariance_pairs)

    def summarize_dies(
        self, lot_id: str, wafer_id: str, dies: Iterable[CleanDieRecord]
    ) -> WaferMomentReport:
        ring_uni: dict[str, dict[str, RunningMomentAccumulator]] = {
            r: {ch: RunningMomentAccumulator(ch) for ch in self.channels} for r in VALID_RINGS
        }
        ring_cov: dict[str, dict[str, RunningCovarianceAccumulator]] = {
            r: {f"{a}:{b}": RunningCovarianceAccumulator(a, b) for a, b in self.covariance_pairs}
            for r in VALID_RINGS
        }
        counts = {
            r: {"obs": 0, "pass": 0, "fail": 0, "miss": 0, "stuck": 0} for r in VALID_RINGS
        }

        for die in dies:
            ring = die.ring if die.ring in counts else "edge_bevel"
            bucket = counts[ring]
            if die.die_availability == SignalAvailability.SENSOR_STUCK_SENTINEL:
                bucket["stuck"] += 1
                continue
            if die.die_availability == SignalAvailability.MISSING_NOT_MEASURED:
                bucket["miss"] += 1
                continue
            bucket["obs"] += 1
            if die.passed is True:
                bucket["pass"] += 1
            elif die.passed is False:
                bucket["fail"] += 1
            for ch in self.channels:
                val = die.observed_value(ch)
                if val is not None:
                    ring_uni[ring][ch].update(val)
            for ch_a, ch_b in self.covariance_pairs:
                va = die.observed_value(ch_a)
                vb = die.observed_value(ch_b)
                if va is not None and vb is not None:
                    ring_cov[ring][f"{ch_a}:{ch_b}"].update(va, vb)

        ring_summaries: dict[str, RingMomentSummary] = {}
        overall_uni: dict[str, ChannelMoments] = {
            ch: RunningMomentAccumulator(ch).snapshot() for ch in self.channels
        }
        overall_cov: dict[str, BivariateMoments] = {
            f"{a}:{b}": RunningCovarianceAccumulator(a, b).snapshot()
            for a, b in self.covariance_pairs
        }
        for ring in VALID_RINGS:
            ch_snaps = {ch: acc.snapshot() for ch, acc in ring_uni[ring].items()}
            cov_snaps = {k: acc.snapshot() for k, acc in ring_cov[ring].items()}
            for ch, snap in ch_snaps.items():
                overall_uni[ch] = merge_channel_moments(overall_uni[ch], snap)
            for k, snap in cov_snaps.items():
                overall_cov[k] = merge_bivariate_moments(overall_cov[k], snap)
            c = counts[ring]
            ring_summaries[ring] = RingMomentSummary(
                ring=ring,
                observed_dies=c["obs"],
                passed_dies=c["pass"],
                failed_dies=c["fail"],
                missing_dies=c["miss"],
                stuck_dies=c["stuck"],
                channel_moments=ch_snaps,
                covariances=cov_snaps,
            )

        constant_channels = tuple(
            sorted(ch for ch, snap in overall_uni.items() if snap.is_constant())
        )
        return WaferMomentReport(
            lot_id=lot_id,
            wafer_id=wafer_id,
            ring_summaries=ring_summaries,
            overall_channels=overall_uni,
            overall_covariances=overall_cov,
            constant_channels=constant_channels,
        )

    def summarize_wafer(self, batch: WaferBatch) -> WaferMomentReport:
        return self.summarize_dies(batch.lot_id, batch.wafer_id, batch.dies)

    def merge_reports(self, reports: Sequence[WaferMomentReport]) -> WaferMomentReport:
        if not reports:
            raise ValueError("Cannot merge empty sequence of WaferMomentReport")
        merged = reports[0]
        for nxt in reports[1:]:
            rings: dict[str, RingMomentSummary] = {}
            for ring in VALID_RINGS:
                r1 = merged.ring_summaries[ring]
                r2 = nxt.ring_summaries[ring]
                ch_m = {
                    ch: merge_channel_moments(r1.channel_moments[ch], r2.channel_moments[ch])
                    for ch in self.channels
                }
                cov_m = {
                    k: merge_bivariate_moments(r1.covariances[k], r2.covariances[k])
                    for k in r1.covariances
                }
                rings[ring] = RingMomentSummary(
                    ring=ring,
                    observed_dies=r1.observed_dies + r2.observed_dies,
                    passed_dies=r1.passed_dies + r2.passed_dies,
                    failed_dies=r1.failed_dies + r2.failed_dies,
                    missing_dies=r1.missing_dies + r2.missing_dies,
                    stuck_dies=r1.stuck_dies + r2.stuck_dies,
                    channel_moments=ch_m,
                    covariances=cov_m,
                )
            overall_ch = {
                ch: merge_channel_moments(merged.overall_channels[ch], nxt.overall_channels[ch])
                for ch in self.channels
            }
            overall_cov = {
                k: merge_bivariate_moments(merged.overall_covariances[k], nxt.overall_covariances[k])
                for k in merged.overall_covariances
            }
            const_ch = tuple(sorted(ch for ch, snap in overall_ch.items() if snap.is_constant()))
            merged = WaferMomentReport(
                lot_id=merged.lot_id,
                wafer_id=merged.wafer_id,
                ring_summaries=rings,
                overall_channels=overall_ch,
                overall_covariances=overall_cov,
                constant_channels=const_ch,
            )
        return merged
