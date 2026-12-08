"""Wafer probe die-stream ingestion, unit normalization, strided map decoding, and causal reorder buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import math
from typing import Any, Iterable

from .contracts import (
    CANONICAL_CHANNELS,
    VALID_RINGS,
    ChannelReading,
    CleanDieRecord,
    DieGridView,
    SignalAvailability,
    WaferBatch,
    WithdrawalNotice,
)

MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "-", "NA", "N/A", "NULL", "NONE", "SKIP", "UNPROBED", "MISSING", "NOT_MEASURED"}
)
STUCK_TOKENS: frozenset[str] = frozenset(
    {"STUCK", "OPEN_PIN", "SHORT_RAIL", "RAIL_SAT", "SENSOR_FAULT", "NAN", "INF", "-INF"}
)
STUCK_NUMERIC_SENTINELS: frozenset[float] = frozenset(
    {-9999.0, 99999.0, -999.9, 9999.9, -99999.0, 1e30, -1e30}
)

CHANNEL_ALIASES: dict[str, str] = {
    "vth": "vth_mv",
    "vth_mv": "vth_mv",
    "iddq": "iddq_ua",
    "iddq_ua": "iddq_ua",
    "rds": "rds_ohm",
    "rds_ohm": "rds_ohm",
}

DEFAULT_UNITS: dict[str, str] = {
    "vth_mv": "mV",
    "iddq_ua": "uA",
    "rds_ohm": "ohm",
}

UNIT_SCALE_TO_CANONICAL: dict[str, dict[str, float]] = {
    "vth_mv": {"v": 1000.0, "mv": 1.0, "uv": 1e-3},
    "iddq_ua": {"ma": 1000.0, "ua": 1.0, "na": 1e-3, "a": 1e6},
    "rds_ohm": {"kohm": 1000.0, "ohm": 1.0, "mohm": 1e-3},
}


def parse_utc_timestamp(value: float | int | str | None, fallback: float | None = None) -> float:
    if value is None:
        if fallback is not None:
            return float(fallback)
        raise ValueError("Timestamp is required")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite numeric timestamp: {value}")
        return float(value)
    text = str(value).strip()
    if not text:
        if fallback is not None:
            return float(fallback)
        raise ValueError("Empty timestamp string")
    try:
        return float(text)
    except ValueError:
        pass
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def classify_ring(
    raw_ring: str | None,
    x: int,
    y: int,
    wafer_center: tuple[float, float] = (0.0, 0.0),
    wafer_radius: float = 10.0,
) -> str:
    if raw_ring is not None:
        key = str(raw_ring).strip().lower()
        if key in VALID_RINGS:
            return key
    radius = max(float(wafer_radius), 1e-6)
    norm_r = math.hypot(float(x) - wafer_center[0], float(y) - wafer_center[1]) / radius
    if norm_r < 0.45:
        return "center"
    if norm_r < 0.72:
        return "mid_ring"
    if norm_r < 0.90:
        return "outer_ring"
    return "edge_bevel"


def classify_and_convert_reading(
    canonical_channel: str,
    raw_value: Any,
    raw_unit: str | None = None,
    pin_status: str | None = None,
) -> ChannelReading:
    unit = DEFAULT_UNITS[canonical_channel] if raw_unit is None else raw_unit.strip()
    if pin_status is not None and str(pin_status).strip().upper() in STUCK_TOKENS:
        return ChannelReading(
            channel=canonical_channel,
            availability=SignalAvailability.SENSOR_STUCK_SENTINEL,
            value=None,
            raw_unit=unit,
            raw_value=raw_value,
        )
    if raw_value is None:
        return ChannelReading(
            channel=canonical_channel,
            availability=SignalAvailability.MISSING_NOT_MEASURED,
            value=None,
            raw_unit=unit,
            raw_value=raw_value,
        )
    if type(raw_value) is float or type(raw_value) is int:
        numeric = float(raw_value)
    elif isinstance(raw_value, bool):
        raise ValueError(f"Boolean is not a valid electrical measurement for {canonical_channel}")
    elif isinstance(raw_value, str):
        token = raw_value.strip()
        upper = token.upper()
        if upper in MISSING_TOKENS:
            return ChannelReading(
                channel=canonical_channel,
                availability=SignalAvailability.MISSING_NOT_MEASURED,
                value=None,
                raw_unit=unit,
                raw_value=raw_value,
            )
        if upper in STUCK_TOKENS:
            return ChannelReading(
                channel=canonical_channel,
                availability=SignalAvailability.SENSOR_STUCK_SENTINEL,
                value=None,
                raw_unit=unit,
                raw_value=raw_value,
            )
        try:
            numeric = float(token.replace(",", ""))
        except ValueError:
            return ChannelReading(
                channel=canonical_channel,
                availability=SignalAvailability.SENSOR_STUCK_SENTINEL,
                value=None,
                raw_unit=unit,
                raw_value=raw_value,
            )
    else:
        numeric = float(raw_value)

    if not math.isfinite(numeric) or numeric in STUCK_NUMERIC_SENTINELS or abs(numeric) >= 1e20:
        return ChannelReading(
            channel=canonical_channel,
            availability=SignalAvailability.SENSOR_STUCK_SENTINEL,
            value=None,
            raw_unit=unit,
            raw_value=raw_value,
        )

    scale_map = UNIT_SCALE_TO_CANONICAL[canonical_channel]
    unit_key = unit.lower()
    if unit_key not in scale_map:
        raise ValueError(f"Unsupported unit '{unit}' for channel '{canonical_channel}'")
    converted = numeric * scale_map[unit_key]
    return ChannelReading(
        channel=canonical_channel,
        availability=SignalAvailability.OBSERVED,
        value=converted,
        raw_unit=unit,
        raw_value=raw_value,
    )


def _compute_order_independent_digest(
    lot_id: str, wafer_id: str, event_ts: float, dies: Iterable[CleanDieRecord]
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"{lot_id}|{wafer_id}|{event_ts:.6f}|".encode("utf-8"))
    ordered = sorted(dies, key=lambda d: (d.die_id, d.x, d.y))
    for d in ordered:
        ch_parts = []
        for ch in CANONICAL_CHANNELS:
            r = d.channels.get(ch)
            if r is None:
                ch_parts.append(f"{ch}:M")
            elif r.availability == SignalAvailability.OBSERVED and r.value is not None:
                ch_parts.append(f"{ch}:O:{r.value:.9g}")
            else:
                ch_parts.append(f"{ch}:{r.availability.value[0]}")
        line = (
            f"{d.die_id},{d.x},{d.y},{d.ring},{d.passed},{d.propensity},"
            f"{d.die_availability.value},{';'.join(ch_parts)}\n"
        )
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()[:24]


class DieStreamIngestService:
    """Ingests raw wafer probe streams, handles strided maps, and maintains causal reorder buffers."""

    def __init__(
        self,
        max_lateness_sec: float = 900.0,
        max_buffered_per_lot: int = 24,
        max_buffered_lots: int = 6,
    ) -> None:
        self.max_lateness_sec = float(max_lateness_sec)
        self.max_buffered_per_lot = max(1, int(max_buffered_per_lot))
        self.max_buffered_lots = max(1, int(max_buffered_lots))
        self._lot_watermarks: dict[str, float] = {}
        self._lot_lru: deque[str] = deque()
        self._lot_order: dict[str, deque[str]] = {}
        self._lot_wafers: dict[str, dict[str, WaferBatch]] = {}

    def normalize_die(
        self,
        raw_die: dict[str, Any],
        default_site_head: str = "HEAD_0",
        wafer_center: tuple[float, float] = (0.0, 0.0),
        wafer_radius: float = 10.0,
    ) -> CleanDieRecord:
        x = int(raw_die.get("x", 0))
        y = int(raw_die.get("y", 0))
        die_id = str(raw_die.get("die_id") or f"D-{x:+d}-{y:+d}")
        ring = classify_ring(raw_die.get("ring"), x, y, wafer_center=wafer_center, wafer_radius=wafer_radius)
        site_head = str(raw_die.get("site_head_id") or default_site_head)

        raw_channels = raw_die.get("channels") or {}
        raw_units = raw_die.get("units") or {}
        pin_statuses = raw_die.get("pin_statuses") or {}
        die_pin_status = raw_die.get("pin_status")

        readings: dict[str, ChannelReading] = {}
        for alias_key, val in raw_channels.items():
            canonical = CHANNEL_ALIASES.get(str(alias_key).strip().lower())
            if canonical is None:
                continue
            unit = raw_units.get(alias_key) or raw_units.get(canonical)
            pstat = pin_statuses.get(alias_key) or pin_statuses.get(canonical) or die_pin_status
            readings[canonical] = classify_and_convert_reading(canonical, val, unit, pstat)

        for ch in CANONICAL_CHANNELS:
            if ch not in readings:
                readings[ch] = ChannelReading(
                    channel=ch,
                    availability=SignalAvailability.MISSING_NOT_MEASURED,
                    value=None,
                    raw_unit=DEFAULT_UNITS[ch],
                    raw_value=None,
                )

        states = {r.availability for r in readings.values()}
        raw_passed = raw_die.get("passed")
        if SignalAvailability.SENSOR_STUCK_SENTINEL in states:
            die_avail = SignalAvailability.SENSOR_STUCK_SENTINEL
            passed: bool | None = None
        elif states == {SignalAvailability.MISSING_NOT_MEASURED} and raw_passed is None:
            die_avail = SignalAvailability.MISSING_NOT_MEASURED
            passed = None
        else:
            die_avail = SignalAvailability.OBSERVED
            if isinstance(raw_passed, bool):
                passed = raw_passed
            elif raw_passed is None:
                passed = None
            elif isinstance(raw_passed, (int, float)):
                passed = bool(raw_passed)
            else:
                token = str(raw_passed).strip().upper()
                if token in MISSING_TOKENS:
                    passed = None
                    die_avail = SignalAvailability.MISSING_NOT_MEASURED
                else:
                    passed = token in {"1", "TRUE", "PASS", "GOOD", "OK"}

        raw_prop = raw_die.get("propensity")
        propensity = None if raw_prop is None else float(raw_prop)
        cluster_label = raw_die.get("cluster_label")
        cluster_int = None if cluster_label is None else int(cluster_label)

        return CleanDieRecord(
            die_id=die_id,
            x=x,
            y=y,
            ring=ring,
            passed=passed,
            propensity=propensity,
            site_head_id=site_head,
            channels=readings,
            die_availability=die_avail,
            cluster_label=cluster_int,
        )

    def ingest_wafer(
        self,
        lot_id: str,
        wafer_id: str,
        dies: Iterable[dict[str, Any]],
        event_ts: float | int | str,
        arrival_ts: float | int | str | None = None,
        site_head_id: str = "HEAD_0",
        wafer_center: tuple[float, float] = (0.0, 0.0),
        wafer_radius: float = 10.0,
        record_in_buffer: bool = True,
    ) -> WaferBatch:
        evt = parse_utc_timestamp(event_ts)
        arr = parse_utc_timestamp(arrival_ts, fallback=evt)
        cleaned: list[CleanDieRecord] = []
        observed = 0
        missing = 0
        stuck = 0
        ring_counts: dict[str, int] = {r: 0 for r in VALID_RINGS}

        for raw_die in dies:
            rec = self.normalize_die(
                raw_die,
                default_site_head=site_head_id,
                wafer_center=wafer_center,
                wafer_radius=wafer_radius,
            )
            cleaned.append(rec)
            ring_counts[rec.ring] = ring_counts.get(rec.ring, 0) + 1
            if rec.die_availability == SignalAvailability.OBSERVED:
                observed += 1
            elif rec.die_availability == SignalAvailability.MISSING_NOT_MEASURED:
                missing += 1
            else:
                stuck += 1

        prev_watermark = self._lot_watermarks.get(lot_id)
        is_late = prev_watermark is not None and evt < prev_watermark
        if prev_watermark is None:
            self._lot_watermarks[lot_id] = evt - self.max_lateness_sec
        else:
            candidate = evt - self.max_lateness_sec
            if candidate > prev_watermark:
                self._lot_watermarks[lot_id] = candidate

        digest = _compute_order_independent_digest(lot_id, wafer_id, evt, cleaned)
        batch = WaferBatch(
            lot_id=str(lot_id),
            wafer_id=str(wafer_id),
            event_ts=evt,
            arrival_ts=arr,
            site_head_id=str(site_head_id),
            dies=tuple(cleaned),
            payload_digest=digest,
            is_late=is_late,
            withdrawn=False,
            observed_die_count=observed,
            missing_die_count=missing,
            stuck_die_count=stuck,
            ring_counts=ring_counts,
        )
        if record_in_buffer:
            self._store_in_buffer(batch)
        return batch

    def ingest_grid_view(
        self,
        lot_id: str,
        wafer_id: str,
        grid_view: DieGridView,
        event_ts: float | int | str,
        arrival_ts: float | int | str | None = None,
        site_head_id: str = "HEAD_0",
        record_in_buffer: bool = True,
    ) -> WaferBatch:
        grid_view.validate()
        center_r = (grid_view.rows - 1) / 2.0 if grid_view.rows > 0 else 0.0
        center_c = (grid_view.cols - 1) / 2.0 if grid_view.cols > 0 else 0.0
        radius = max(math.hypot(center_r, center_c), 1.0)

        extracted: list[dict[str, Any]] = []
        for r in range(grid_view.rows):
            for c in range(grid_view.cols):
                cell = grid_view.at(r, c)
                if cell is None:
                    continue
                item = dict(cell)
                item.setdefault("x", c)
                item.setdefault("y", r)
                item.setdefault("die_id", f"D-{item['x']}-{item['y']}")
                extracted.append(item)

        return self.ingest_wafer(
            lot_id=lot_id,
            wafer_id=wafer_id,
            dies=extracted,
            event_ts=event_ts,
            arrival_ts=arrival_ts,
            site_head_id=site_head_id,
            wafer_center=(center_c, center_r),
            wafer_radius=radius,
            record_in_buffer=record_in_buffer,
        )

    def _store_in_buffer(self, batch: WaferBatch) -> None:
        if batch.lot_id not in self._lot_wafers:
            self._lot_lru.append(batch.lot_id)
            while len(self._lot_lru) > self.max_buffered_lots:
                evict_lot = self._lot_lru.popleft()
                self._lot_wafers.pop(evict_lot, None)
                self._lot_order.pop(evict_lot, None)
        lot_map = self._lot_wafers.setdefault(batch.lot_id, {})
        order = self._lot_order.setdefault(batch.lot_id, deque())
        if batch.wafer_id not in lot_map:
            order.append(batch.wafer_id)
        lot_map[batch.wafer_id] = batch
        while len(order) > self.max_buffered_per_lot:
            oldest_id = order.popleft()
            lot_map.pop(oldest_id, None)

    def causal_slice(self, lot_id: str, as_of_ts: float | int | str) -> list[WaferBatch]:
        cutoff = parse_utc_timestamp(as_of_ts)
        lot_map = self._lot_wafers.get(lot_id, {})
        eligible = [
            b for b in lot_map.values() if not b.withdrawn and b.event_ts <= cutoff
        ]
        eligible.sort(key=lambda item: (item.event_ts, item.wafer_id))
        return eligible

    def withdraw_wafer(self, lot_id: str, wafer_id: str) -> WithdrawalNotice:
        lot_map = self._lot_wafers.get(lot_id, {})
        existing = lot_map.get(wafer_id)
        if existing is None:
            return WithdrawalNotice(
                lot_id=lot_id,
                wafer_id=wafer_id,
                withdrawn_event_ts=None,
                recalculate_from_ts=None,
                affected_wafer_ids=(),
                found=False,
            )
        retracted = replace(existing, withdrawn=True)
        lot_map[wafer_id] = retracted
        affected = [
            b.wafer_id
            for b in sorted(lot_map.values(), key=lambda item: (item.event_ts, item.wafer_id))
            if not b.withdrawn and b.event_ts >= existing.event_ts
        ]
        return WithdrawalNotice(
            lot_id=lot_id,
            wafer_id=wafer_id,
            withdrawn_event_ts=existing.event_ts,
            recalculate_from_ts=existing.event_ts,
            affected_wafer_ids=tuple(affected),
            found=True,
        )

    def lot_watermark(self, lot_id: str) -> float | None:
        return self._lot_watermarks.get(lot_id)
