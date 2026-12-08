"""Radial ring normalization service with policy-versioned cache, clipping, and invariance checks."""

from __future__ import annotations

from dataclasses import replace
import math
import statistics
from typing import Iterable, Sequence

from wafer_probe_stat.die_stream_ingest.contracts import (
    CANONICAL_CHANNELS,
    VALID_RINGS,
    ChannelReading,
    CleanDieRecord,
    SignalAvailability,
    WaferBatch,
)
from wafer_probe_stat.fab_policy_wal.contracts import (
    ChannelBaseline,
    PolicyBundle,
    RingPolicySpec,
)
from wafer_probe_stat.radial_moments_engine.contracts import WaferMomentReport

from .contracts import (
    AffineInvarianceReport,
    NormalizedDieVector,
    RingNormalizationSummary,
    WaferNormalizationResult,
)

RAW_Z_HARD_BOUND = 50.0


def robust_standardize_series(
    values: Sequence[float],
    clip_z: float = 6.0,
    variance_floor: float = 1e-12,
) -> tuple[list[float], bool]:
    """Shift- and scale-invariant standardization for a standalone numeric series."""
    if not values:
        return [], False
    clean = [float(v) for v in values]
    med = statistics.median(clean)
    abs_devs = [abs(v - med) for v in clean]
    mad = statistics.median(abs_devs) * 1.4826
    if mad > variance_floor:
        scale = mad
        is_const = False
    else:
        anchor = clean[0]
        shifted = [v - anchor for v in clean]
        mean_off = math.fsum(shifted) / len(shifted)
        var = math.fsum((u - mean_off) ** 2 for u in shifted) / max(1, len(shifted) - 1)
        if var <= variance_floor:
            return [0.0 for _ in clean], True
        scale = math.sqrt(var + variance_floor)
        med = anchor + mean_off
        is_const = False
    out = [max(-clip_z, min(clip_z, (v - med) / scale)) for v in clean]
    return out, is_const


class _CompiledRingTable:
    __slots__ = ("clip_z", "variance_floor", "ring_params")

    def __init__(self, policy: PolicyBundle) -> None:
        self.clip_z = float(policy.normalization.get("clip_z", 6.0))
        self.variance_floor = max(1e-15, float(policy.normalization.get("variance_floor", 1e-9)))
        self.ring_params: dict[str, dict[str, tuple[float, float, float, bool]]] = {}
        for ring, spec in policy.ring_specs.items():
            table: dict[str, tuple[float, float, float, bool]] = {}
            for ch, base in spec.channel_baselines.items():
                is_zero_scale = base.scale <= 1e-12
                eff_scale = math.sqrt(base.scale * base.scale + self.variance_floor)
                table[ch] = (base.center, eff_scale, max(0.0, base.weight), is_zero_scale)
            self.ring_params[ring] = table


class WaferScaleNormalizer:
    """Normalizes electrical probe signals per radial ring under locked policy versions."""

    def __init__(self) -> None:
        self._cache_key: tuple[int, str] | None = None
        self._compiled: _CompiledRingTable | None = None
        self._cache_rebuilds = 0

    @property
    def active_cache_key(self) -> tuple[int, str] | None:
        return self._cache_key

    @property
    def cache_rebuild_count(self) -> int:
        return self._cache_rebuilds

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._compiled = None

    def _get_table(self, policy: PolicyBundle) -> tuple[_CompiledRingTable, bool]:
        key = (policy.version, policy.policy_hash)
        if self._cache_key == key and self._compiled is not None:
            return self._compiled, True
        compiled = _CompiledRingTable(policy)
        self._cache_key = key
        self._compiled = compiled
        self._cache_rebuilds += 1
        return compiled, False

    def normalize_die(self, die: CleanDieRecord, policy: PolicyBundle) -> NormalizedDieVector:
        table, _ = self._get_table(policy)
        return self._normalize_die_with_table(die, policy.version, policy.policy_hash, table)

    def _normalize_die_with_table(
        self,
        die: CleanDieRecord,
        policy_version: int,
        policy_hash: str,
        table: _CompiledRingTable,
    ) -> NormalizedDieVector:
        ring = die.ring if die.ring in table.ring_params else "edge_bevel"
        ring_cfg = table.ring_params[ring]
        z_scores: dict[str, float] = {}
        raw_bounded: dict[str, float] = {}
        clipped: list[str] = []
        constant: list[str] = []

        weighted_abs_sum = 0.0
        weight_total = 0.0
        sq_energy_sum = 0.0
        observed_ch_count = 0

        for ch in CANONICAL_CHANNELS:
            val = die.observed_value(ch)
            if val is None or ch not in ring_cfg:
                continue
            center, eff_scale, weight, is_zero_scale = ring_cfg[ch]
            if is_zero_scale:
                constant.append(ch)
                raw_z = 0.0 if abs(val - center) <= table.variance_floor else (val - center) / eff_scale
            else:
                raw_z = (val - center) / eff_scale
            bounded_raw = max(-RAW_Z_HARD_BOUND, min(RAW_Z_HARD_BOUND, raw_z))
            if abs(raw_z) > table.clip_z:
                clipped.append(ch)
            clipped_z = max(-table.clip_z, min(table.clip_z, raw_z))
            z_scores[ch] = clipped_z
            raw_bounded[ch] = bounded_raw
            weighted_abs_sum += weight * abs(clipped_z)
            weight_total += weight
            sq_energy_sum += bounded_raw * bounded_raw
            observed_ch_count += 1

        composite = weighted_abs_sum / weight_total if weight_total > 0.0 else 0.0
        energy = math.sqrt(sq_energy_sum / observed_ch_count) if observed_ch_count > 0 else 0.0

        return NormalizedDieVector(
            die_id=die.die_id,
            ring=ring,
            z_scores=z_scores,
            raw_bounded_z=raw_bounded,
            clipped_channels=tuple(clipped),
            constant_channels=tuple(constant),
            composite_score=composite,
            energy_distance=energy,
            policy_version=policy_version,
            policy_hash=policy_hash,
        )

    def normalize_batch(
        self, dies: Iterable[CleanDieRecord], policy: PolicyBundle
    ) -> list[NormalizedDieVector]:
        table, _ = self._get_table(policy)
        return [
            self._normalize_die_with_table(die, policy.version, policy.policy_hash, table)
            for die in dies
            if die.die_availability == SignalAvailability.OBSERVED
        ]

    def normalize_wafer(
        self,
        batch: WaferBatch,
        policy: PolicyBundle,
        moments: WaferMomentReport | None = None,
    ) -> WaferNormalizationResult:
        table, cache_hit = self._get_table(policy)
        vectors: list[NormalizedDieVector] = []
        ring_buckets: dict[str, list[NormalizedDieVector]] = {r: [] for r in VALID_RINGS}
        wafer_const: set[str] = set()
        if moments is not None:
            wafer_const.update(moments.constant_channels)

        total_channel_obs = 0
        total_clipped_obs = 0
        wafer_max_abs_z = 0.0
        wafer_max_raw_z = 0.0

        for die in batch.dies:
            if die.die_availability != SignalAvailability.OBSERVED:
                continue
            vec = self._normalize_die_with_table(die, policy.version, policy.policy_hash, table)
            vectors.append(vec)
            ring_buckets[vec.ring].append(vec)
            wafer_const.update(vec.constant_channels)
            total_channel_obs += len(vec.z_scores)
            total_clipped_obs += len(vec.clipped_channels)
            for z_val in vec.z_scores.values():
                if abs(z_val) > wafer_max_abs_z:
                    wafer_max_abs_z = abs(z_val)
            for rz_val in vec.raw_bounded_z.values():
                if abs(rz_val) > wafer_max_raw_z:
                    wafer_max_raw_z = abs(rz_val)

        ring_summaries: dict[str, RingNormalizationSummary] = {}
        for ring in VALID_RINGS:
            items = ring_buckets[ring]
            if not items:
                ring_summaries[ring] = RingNormalizationSummary(
                    ring=ring,
                    sample_count=0,
                    mean_abs_z=0.0,
                    max_abs_z=0.0,
                    mean_composite_score=0.0,
                    clipped_count=0,
                    constant_channels=(),
                    channel_mean_z={},
                )
                continue
            ch_sums: dict[str, list[float]] = {ch: [] for ch in CANONICAL_CHANNELS}
            abs_z_vals: list[float] = []
            ring_max = 0.0
            clipped_cnt = 0
            ring_const: set[str] = set()
            comp_vals: list[float] = []
            for vec in items:
                comp_vals.append(vec.composite_score)
                clipped_cnt += len(vec.clipped_channels)
                ring_const.update(vec.constant_channels)
                for ch, z_val in vec.z_scores.items():
                    ch_sums[ch].append(z_val)
                    az = abs(z_val)
                    abs_z_vals.append(az)
                    if az > ring_max:
                        ring_max = az
            ring_summaries[ring] = RingNormalizationSummary(
                ring=ring,
                sample_count=len(items),
                mean_abs_z=math.fsum(abs_z_vals) / len(abs_z_vals) if abs_z_vals else 0.0,
                max_abs_z=ring_max,
                mean_composite_score=math.fsum(comp_vals) / len(comp_vals),
                clipped_count=clipped_cnt,
                constant_channels=tuple(sorted(ring_const)),
                channel_mean_z={
                    ch: math.fsum(vals) / len(vals)
                    for ch, vals in ch_sums.items()
                    if vals
                },
            )

        mean_energy = (
            math.fsum(v.energy_distance for v in vectors) / len(vectors) if vectors else 0.0
        )
        mean_comp = (
            math.fsum(v.composite_score for v in vectors) / len(vectors) if vectors else 0.0
        )
        clipped_ratio = total_clipped_obs / total_channel_obs if total_channel_obs > 0 else 0.0

        return WaferNormalizationResult(
            lot_id=batch.lot_id,
            wafer_id=batch.wafer_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            die_vectors=tuple(vectors),
            ring_summaries=ring_summaries,
            wafer_max_abs_z=wafer_max_abs_z,
            wafer_max_raw_z=wafer_max_raw_z,
            wafer_mean_energy=mean_energy,
            wafer_composite_score=mean_comp,
            clipped_ratio=clipped_ratio,
            constant_channels=tuple(sorted(wafer_const)),
            cache_hit=cache_hit,
        )

    def verify_affine_invariance(
        self,
        batch: WaferBatch,
        policy: PolicyBundle,
        channel: str,
        scale_factor: float,
        shift_offset: float,
        tol: float = 1e-6,
    ) -> AffineInvarianceReport:
        if scale_factor <= 0.0:
            raise ValueError("Affine scale_factor must be strictly positive")
        orig = self.normalize_wafer(batch, policy)

        scaled_dies: list[CleanDieRecord] = []
        for die in batch.dies:
            new_channels = dict(die.channels)
            reading = new_channels.get(channel)
            if reading is not None and reading.availability == SignalAvailability.OBSERVED and reading.value is not None:
                new_channels[channel] = ChannelReading(
                    channel=reading.channel,
                    availability=reading.availability,
                    value=reading.value * scale_factor + shift_offset,
                    raw_unit=reading.raw_unit,
                    raw_value=reading.raw_value,
                )
            scaled_dies.append(replace(die, channels=new_channels))

        scaled_specs: dict[str, RingPolicySpec] = {}
        for ring, spec in policy.ring_specs.items():
            new_baselines = dict(spec.channel_baselines)
            if channel in new_baselines:
                b = new_baselines[channel]
                new_baselines[channel] = ChannelBaseline(
                    center=b.center * scale_factor + shift_offset,
                    scale=b.scale * scale_factor,
                    weight=b.weight,
                )
            scaled_specs[ring] = replace(spec, channel_baselines=new_baselines)

        scaled_norm = dict(policy.normalization)
        scaled_norm["variance_floor"] = float(scaled_norm.get("variance_floor", 1e-9)) * (scale_factor ** 2)
        scaled_policy = PolicyBundle(
            version=policy.version + 100000,
            policy_name=policy.policy_name,
            recipe_id=policy.recipe_id,
            status=policy.status,
            policy_hash=policy.policy_hash + "_affine",
            parent_version=policy.version,
            effective_from_ts=policy.effective_from_ts,
            max_lateness_sec=policy.max_lateness_sec,
            ring_specs=scaled_specs,
            normalization=scaled_norm,
            calibration=policy.calibration,
            drift=policy.drift,
            disposition=policy.disposition,
        )
        scaled_batch = replace(batch, dies=tuple(scaled_dies))
        transformed = self.normalize_wafer(scaled_batch, scaled_policy)

        max_z_diff = 0.0
        max_comp_diff = 0.0
        for v1, v2 in zip(orig.die_vectors, transformed.die_vectors):
            if channel in v1.z_scores and channel in v2.z_scores:
                max_z_diff = max(max_z_diff, abs(v1.z_scores[channel] - v2.z_scores[channel]))
            max_comp_diff = max(max_comp_diff, abs(v1.composite_score - v2.composite_score))

        return AffineInvarianceReport(
            channel=channel,
            scale_factor=scale_factor,
            shift_offset=shift_offset,
            checked_dies=len(orig.die_vectors),
            max_z_diff=max_z_diff,
            max_composite_diff=max_comp_diff,
            is_invariant=(max_z_diff <= tol and max_comp_diff <= tol),
        )
