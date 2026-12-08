"""Inverse-propensity debiasing and hierarchical shrinkage for sparse wafer edge rings."""

from __future__ import annotations

import math
from typing import Iterable

from wafer_probe_stat.die_stream_ingest.contracts import (
    VALID_RINGS,
    CleanDieRecord,
    SignalAvailability,
    WaferBatch,
)
from wafer_probe_stat.fab_policy_wal.contracts import PolicyBundle, RingPolicySpec
from wafer_probe_stat.radial_moments_engine.contracts import WaferMomentReport

from .contracts import RingDebiasEstimate, WaferYieldCorrection


def compute_effective_sample_size(weights: Iterable[float]) -> float:
    w_sum = 0.0
    w_sq_sum = 0.0
    for w in weights:
        wf = float(w)
        if wf > 0.0:
            w_sum += wf
            w_sq_sum += wf * wf
    if w_sq_sum <= 1e-18:
        return 0.0
    return (w_sum * w_sum) / w_sq_sum


def shrink_ring_failure_rate(
    failed_count: int,
    decided_count: int,
    prior_fail_rate: float,
    shrinkage_strength: float,
) -> tuple[float, float]:
    """Compute smoothed ring failure rate balancing sparse observed counts with baseline prior."""
    prior = max(0.0, min(1.0, float(prior_fail_rate)))
    kappa = max(0.0, float(shrinkage_strength))
    denom = float(decided_count) + kappa
    if denom <= 1e-12:
        return prior, 0.0
    shrunk = (float(failed_count) + kappa * prior) / denom
    weight = float(decided_count) / denom
    return max(0.0, min(1.0, shrunk)), weight


class BlindspotIPWCorrector:
    """Corrects spatial ring selection bias while controlling variance in sparse edge strata."""

    def __init__(self, sparse_ring_threshold: int = 8) -> None:
        self.sparse_ring_threshold = max(1, int(sparse_ring_threshold))
        self._prior_cache_key: tuple[int, str] | None = None
        self._ring_specs_cache: dict[str, RingPolicySpec] = {}
        self._total_population_cache = 1

    def invalidate_cache(self) -> None:
        self._prior_cache_key = None
        self._ring_specs_cache = {}
        self._total_population_cache = 1

    def _sync_policy(self, policy: PolicyBundle) -> None:
        key = (policy.version, policy.policy_hash)
        if self._prior_cache_key == key:
            return
        self._ring_specs_cache = dict(policy.ring_specs)
        self._total_population_cache = max(
            1, sum(spec.population_dies for spec in self._ring_specs_cache.values())
        )
        self._prior_cache_key = key

    def correct_wafer(
        self,
        batch: WaferBatch,
        policy: PolicyBundle,
        moments: WaferMomentReport | None = None,
    ) -> WaferYieldCorrection:
        self._sync_policy(policy)
        prop_floor = max(1e-4, float(policy.normalization.get("propensity_floor", 0.04)))
        max_weight = max(1.0, float(policy.normalization.get("max_ipw_weight", 25.0)))

        ring_dies: dict[str, list[CleanDieRecord]] = {r: [] for r in VALID_RINGS}
        for die in batch.dies:
            ring_key = die.ring if die.ring in ring_dies else "edge_bevel"
            ring_dies[ring_key].append(die)

        ring_estimates: dict[str, RingDebiasEstimate] = {}
        all_die_weights: list[float] = []
        ipw_fail_weight_sum = 0.0
        ipw_total_weight_sum = 0.0

        total_passed = 0
        total_failed = 0
        total_missing = 0
        total_stuck = 0
        covered_population = 0

        eb_weighted_fail_num = 0.0
        eb_weighted_pop_den = 0.0
        reason_codes: list[str] = []

        for ring in VALID_RINGS:
            spec = self._ring_specs_cache[ring]
            dies_in_ring = ring_dies[ring]
            passed = 0
            failed = 0
            missing = 0
            stuck = 0
            die_weights: list[float] = []
            die_fail_weights: list[float] = []
            propensities: list[float] = []
            clipped_any = False

            for die in dies_in_ring:
                if die.die_availability == SignalAvailability.SENSOR_STUCK_SENTINEL:
                    stuck += 1
                    continue
                if die.die_availability == SignalAvailability.MISSING_NOT_MEASURED or die.passed is None:
                    missing += 1
                    continue
                if die.passed:
                    passed += 1
                else:
                    failed += 1
                raw_p = die.propensity if die.propensity is not None else spec.planned_propensity
                if not math.isfinite(raw_p) or raw_p <= 0.0:
                    raw_p = spec.planned_propensity
                propensities.append(raw_p)
                bounded_p = max(prop_floor, min(1.0, raw_p))
                if raw_p < prop_floor:
                    clipped_any = True
                w = min(max_weight, 1.0 / bounded_p)
                if (1.0 / bounded_p) > max_weight:
                    clipped_any = True
                die_weights.append(w)
                if not die.passed:
                    die_fail_weights.append(w)

            decided = passed + failed
            total_passed += passed
            total_failed += failed
            total_missing += missing
            total_stuck += stuck

            if decided > 0:
                covered_population += spec.population_dies
                raw_fail_rate: float | None = failed / decided
                ring_w_sum = math.fsum(die_weights)
                ring_fail_w_sum = math.fsum(die_fail_weights)
                ipw_total_weight_sum += ring_w_sum
                ipw_fail_weight_sum += ring_fail_w_sum
                all_die_weights.extend(die_weights)
                mean_w = ring_w_sum / decided
                eff_n = compute_effective_sample_size(die_weights)
                # Realized propensity incorporates unprobed/skipped missing sites
                obs_fraction = decided / max(1, decided + missing)
                mean_raw_p = math.fsum(propensities) / len(propensities)
                eff_prop = max(prop_floor, min(1.0, mean_raw_p * obs_fraction))
            else:
                raw_fail_rate = None
                mean_w = min(max_weight, 1.0 / max(prop_floor, spec.planned_propensity))
                eff_n = 0.0
                eff_prop = max(prop_floor, spec.planned_propensity)

            shrunk_fail, shrink_w = shrink_ring_failure_rate(
                failed_count=failed,
                decided_count=decided,
                prior_fail_rate=spec.prior_fail_rate,
                shrinkage_strength=spec.shrinkage_strength,
            )
            is_sparse = decided < self.sparse_ring_threshold

            # Blend population weight with empirical realization for outer/edge strata
            pop_weight = float(spec.population_dies)
            eb_weighted_fail_num += pop_weight * shrunk_fail
            eb_weighted_pop_den += pop_weight

            ring_estimates[ring] = RingDebiasEstimate(
                ring=ring,
                population_dies=spec.population_dies,
                sampled_decided_dies=decided,
                passed_dies=passed,
                failed_dies=failed,
                missing_dies=missing,
                stuck_dies=stuck,
                raw_fail_rate=raw_fail_rate,
                shrunk_fail_rate=shrunk_fail,
                prior_fail_rate=spec.prior_fail_rate,
                shrinkage_weight=shrink_w,
                planned_propensity=spec.planned_propensity,
                effective_propensity=eff_prop,
                mean_ipw_weight=mean_w,
                effective_n=eff_n,
                is_sparse=is_sparse,
                propensity_clipped=clipped_any,
            )

        total_decided = total_passed + total_failed
        eb_ipw_fail_rate = (
            eb_weighted_fail_num / eb_weighted_pop_den if eb_weighted_pop_den > 0.0 else 0.0
        )

        if total_decided > 0:
            raw_fail_rate_all = total_failed / total_decided
            hajek_ipw_fail = (
                ipw_fail_weight_sum / ipw_total_weight_sum
                if ipw_total_weight_sum > 1e-12
                else raw_fail_rate_all
            )
        else:
            raw_fail_rate_all = eb_ipw_fail_rate
            hajek_ipw_fail = eb_ipw_fail_rate
            reason_codes.append("NO_DECIDED_DIES_PRIOR_FALLBACK")

        raw_yield = max(0.0, min(1.0, 1.0 - raw_fail_rate_all))
        ipw_yield = max(0.0, min(1.0, 1.0 - hajek_ipw_fail))
        eb_ipw_yield = max(0.0, min(1.0, 1.0 - eb_ipw_fail_rate))
        yield_bias_delta = raw_yield - ipw_yield

        total_eff_n = compute_effective_sample_size(all_die_weights)
        edge_eff_n = ring_estimates["edge_bevel"].effective_n
        ring_coverage = covered_population / self._total_population_cache

        if total_stuck > 0:
            reason_codes.append("STUCK_SENSOR_FILTERED")
        if any(est.propensity_clipped for est in ring_estimates.values()):
            reason_codes.append("IPW_WEIGHT_CAPPED")
        if ring_estimates["edge_bevel"].is_sparse:
            reason_codes.append("EDGE_RING_SPARSE_SHRUNK")
        if moments is not None and moments.constant_channels:
            reason_codes.append("CONSTANT_CHANNEL_DETECTED")

        return WaferYieldCorrection(
            lot_id=batch.lot_id,
            wafer_id=batch.wafer_id,
            policy_version=policy.version,
            policy_hash=policy.policy_hash,
            raw_yield_est=raw_yield,
            ipw_yield_est=ipw_yield,
            eb_ipw_yield_est=eb_ipw_yield,
            raw_fail_rate=raw_fail_rate_all,
            ipw_fail_rate=hajek_ipw_fail,
            eb_ipw_fail_rate=eb_ipw_fail_rate,
            yield_bias_delta=yield_bias_delta,
            total_effective_n=total_eff_n,
            edge_effective_n=edge_eff_n,
            ring_coverage_ratio=ring_coverage,
            total_decided_dies=total_decided,
            total_missing_dies=total_missing,
            total_stuck_dies=total_stuck,
            ring_estimates=ring_estimates,
            reason_codes=tuple(sorted(set(reason_codes))),
        )
