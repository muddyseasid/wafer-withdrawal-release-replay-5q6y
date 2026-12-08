"""Contracts for wafer die-stream ingestion, three-state missingness, and strided grid views."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence


VALID_RINGS: tuple[str, ...] = ("center", "mid_ring", "outer_ring", "edge_bevel")
CANONICAL_CHANNELS: tuple[str, ...] = ("vth_mv", "iddq_ua", "rds_ohm")


class SignalAvailability(str, Enum):
    OBSERVED = "OBSERVED"
    MISSING_NOT_MEASURED = "MISSING_NOT_MEASURED"
    SENSOR_STUCK_SENTINEL = "SENSOR_STUCK_SENTINEL"


@dataclass(frozen=True, slots=True)
class ChannelReading:
    channel: str
    availability: SignalAvailability
    value: float | None
    raw_unit: str
    raw_value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "availability": self.availability.value,
            "value": self.value,
            "raw_unit": self.raw_unit,
        }


@dataclass(frozen=True, slots=True)
class CleanDieRecord:
    die_id: str
    x: int
    y: int
    ring: str
    passed: bool | None
    propensity: float | None
    site_head_id: str
    channels: dict[str, ChannelReading]
    die_availability: SignalAvailability
    cluster_label: int | None = None

    def observed_value(self, channel: str) -> float | None:
        reading = self.channels.get(channel)
        if reading is None or reading.availability != SignalAvailability.OBSERVED:
            return None
        return reading.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "die_id": self.die_id,
            "x": self.x,
            "y": self.y,
            "ring": self.ring,
            "passed": self.passed,
            "propensity": self.propensity,
            "site_head_id": self.site_head_id,
            "die_availability": self.die_availability.value,
            "cluster_label": self.cluster_label,
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
        }


@dataclass(frozen=True)
class WaferBatch:
    lot_id: str
    wafer_id: str
    event_ts: float
    arrival_ts: float
    site_head_id: str
    dies: tuple[CleanDieRecord, ...]
    payload_digest: str
    is_late: bool = False
    withdrawn: bool = False
    observed_die_count: int = 0
    missing_die_count: int = 0
    stuck_die_count: int = 0
    ring_counts: dict[str, int] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wafer_id": self.wafer_id,
            "event_ts": self.event_ts,
            "arrival_ts": self.arrival_ts,
            "site_head_id": self.site_head_id,
            "total_dies": len(self.dies),
            "observed_die_count": self.observed_die_count,
            "missing_die_count": self.missing_die_count,
            "stuck_die_count": self.stuck_die_count,
            "is_late": self.is_late,
            "withdrawn": self.withdrawn,
            "payload_digest": self.payload_digest,
            "ring_counts": dict(self.ring_counts),
        }


@dataclass(frozen=True)
class DieGridView:
    """Explicit 2D strided view over a flat wafer die map buffer."""

    buffer: Sequence[dict[str, Any] | None]
    rows: int
    cols: int
    row_stride: int
    col_stride: int
    offset: int = 0

    def validate(self) -> None:
        if self.rows < 0 or self.cols < 0:
            raise ValueError("Grid rows and cols must be non-negative")
        if self.offset < 0:
            raise ValueError("Grid offset must be non-negative")
        if self.rows == 0 or self.cols == 0:
            return
        corners = (
            self.offset,
            self.offset + (self.rows - 1) * self.row_stride,
            self.offset + (self.cols - 1) * self.col_stride,
            self.offset + (self.rows - 1) * self.row_stride + (self.cols - 1) * self.col_stride,
        )
        buf_len = len(self.buffer)
        for idx in corners:
            if idx < 0 or idx >= buf_len:
                raise IndexError(f"Strided wafer grid index {idx} out of buffer bounds [0, {buf_len})")

    def at(self, row: int, col: int) -> dict[str, Any] | None:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError(f"Coordinate ({row}, {col}) outside ({self.rows}, {self.cols})")
        return self.buffer[self.offset + row * self.row_stride + col * self.col_stride]

    def transpose(self) -> DieGridView:
        return DieGridView(
            buffer=self.buffer,
            rows=self.cols,
            cols=self.rows,
            row_stride=self.col_stride,
            col_stride=self.row_stride,
            offset=self.offset,
        )


@dataclass(frozen=True)
class WithdrawalNotice:
    lot_id: str
    wafer_id: str
    withdrawn_event_ts: float | None
    recalculate_from_ts: float | None
    affected_wafer_ids: tuple[str, ...]
    found: bool
