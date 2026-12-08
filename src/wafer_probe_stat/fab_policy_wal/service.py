"""SQLite WAL store for probe policy versions, rollbacks, drift checkpoints, and decision snapshots."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from .contracts import (
    DecisionSnapshot,
    DriftCheckpoint,
    PolicyBundle,
    PolicyNotFoundError,
    PolicyStatus,
    PolicyVersionConflictError,
    ReplayJob,
    ReplayJobStatus,
    WaferFeatureSnapshot,
    WaferGateStatus,
)


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_default_policy_payload(config_path: str | Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "config" / "defaults.json")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("Default probe policy configuration file defaults.json not found")


class FabPolicyWalStore:
    """Thread-safe SQLite WAL backing store for policy lifecycle and idempotent decisions."""

    def __init__(self, db_path: str | Path, config_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._active_cache: PolicyBundle | None = None
        self._canary_cache: PolicyBundle | None = None
        self._configure_wal()
        self._init_schema()
        self._bootstrap_if_empty(config_path)

    def _configure_wal(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    version INTEGER PRIMARY KEY,
                    policy_name TEXT NOT NULL,
                    recipe_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    parent_version INTEGER,
                    effective_from_ts REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_snapshots (
                    idempotency_key TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    wafer_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    action TEXT NOT NULL,
                    calibrated_defect_prob REAL NOT NULL,
                    ipw_yield_est REAL NOT NULL,
                    raw_yield_est REAL NOT NULL,
                    drift_level TEXT NOT NULL,
                    is_ood INTEGER NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    retracted INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_lot_wafer
                    ON decision_snapshots(lot_id, wafer_id, retracted);

                CREATE TABLE IF NOT EXISTS drift_checkpoints (
                    lot_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    last_event_ts REAL NOT NULL,
                    window_count INTEGER NOT NULL,
                    consecutive_alerts INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (lot_id, policy_version, policy_hash)
                );

                CREATE TABLE IF NOT EXISTS policy_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    policy_version INTEGER,
                    detail_json TEXT NOT NULL,
                    created_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS wafer_feature_snapshots (
                    lot_id TEXT NOT NULL,
                    wafer_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    retracted INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (lot_id, wafer_id)
                );

                CREATE INDEX IF NOT EXISTS idx_feature_lot_event
                    ON wafer_feature_snapshots(lot_id, retracted, event_ts);

                CREATE TABLE IF NOT EXISTS replay_jobs (
                    job_id TEXT PRIMARY KEY,
                    lot_id TEXT NOT NULL,
                    withdrawn_wafer_id TEXT NOT NULL,
                    withdrawn_event_ts REAL NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    recalculate_from_ts REAL NOT NULL,
                    last_processed_ts REAL NOT NULL,
                    replay_seq INTEGER NOT NULL,
                    processed_json TEXT NOT NULL,
                    held_json TEXT NOT NULL,
                    superseded_decision_count INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_replay_jobs_lot_status
                    ON replay_jobs(lot_id, status);

                CREATE TABLE IF NOT EXISTS replay_gates (
                    lot_id TEXT NOT NULL,
                    wafer_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    gate_status TEXT NOT NULL,
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (lot_id, wafer_id)
                );

                CREATE TABLE IF NOT EXISTS wafer_withdrawals (
                    lot_id TEXT NOT NULL,
                    wafer_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (lot_id, wafer_id)
                );
                """
            )
            self._migrate_decision_supersession()

    def _migrate_decision_supersession(self) -> None:
        """Add supersession columns when opening a database created by an older schema."""
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(decision_snapshots)")}
        if "superseded_by_job" not in cols:
            self._conn.execute(
                "ALTER TABLE decision_snapshots ADD COLUMN superseded_by_job TEXT"
            )
        if "replay_seq" not in cols:
            self._conn.execute("ALTER TABLE decision_snapshots ADD COLUMN replay_seq INTEGER NOT NULL DEFAULT 0")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_decisions_active_replay "
            "ON decision_snapshots(lot_id, wafer_id, retracted, superseded_by_job)"
        )

    def _bootstrap_if_empty(self, config_path: str | Path | None) -> None:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM policy_versions").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            payload = load_default_policy_payload(config_path)
            now = time.time()
            bundle = PolicyBundle.from_payload(
                version=1,
                status=PolicyStatus.ACTIVE,
                parent_version=None,
                effective_from_ts=now,
                payload=payload,
            )
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_policy_row(bundle, now)
                self._insert_event("BOOTSTRAP", "system", 1, {"policy_hash": bundle.policy_hash}, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _insert_policy_row(self, bundle: PolicyBundle, created_ts: float) -> None:
        payload_json = json.dumps(bundle.payload_dict(), sort_keys=True, ensure_ascii=True)
        self._conn.execute(
            """
            INSERT INTO policy_versions(
                version, policy_name, recipe_id, status, policy_hash,
                parent_version, effective_from_ts, payload_json, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle.version,
                bundle.policy_name,
                bundle.recipe_id,
                bundle.status.value,
                bundle.policy_hash,
                bundle.parent_version,
                bundle.effective_from_ts,
                payload_json,
                created_ts,
            ),
        )

    def _insert_event(
        self,
        event_type: str,
        actor: str,
        policy_version: int | None,
        detail: dict[str, Any],
        created_ts: float,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO policy_events(event_type, actor, policy_version, detail_json, created_ts)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_type, actor, policy_version, json.dumps(detail, sort_keys=True), created_ts),
        )

    @staticmethod
    def _row_to_bundle(row: sqlite3.Row) -> PolicyBundle:
        payload = json.loads(row["payload_json"])
        return PolicyBundle.from_payload(
            version=int(row["version"]),
            status=PolicyStatus(row["status"]),
            parent_version=int(row["parent_version"]) if row["parent_version"] is not None else None,
            effective_from_ts=float(row["effective_from_ts"]),
            payload=payload,
            policy_hash=str(row["policy_hash"]),
        )

    def get_active_policy(self, prefer_canary: bool = False) -> PolicyBundle:
        with self._lock:
            if prefer_canary:
                if self._canary_cache is not None:
                    return self._canary_cache
                canary_row = self._conn.execute(
                    "SELECT * FROM policy_versions WHERE status = ? ORDER BY version DESC LIMIT 1",
                    (PolicyStatus.CANARY.value,),
                ).fetchone()
                if canary_row is not None:
                    bundle = self._row_to_bundle(canary_row)
                    self._canary_cache = bundle
                    return bundle
            if self._active_cache is not None:
                return self._active_cache
            row = self._conn.execute(
                "SELECT * FROM policy_versions WHERE status = ? ORDER BY version DESC LIMIT 1",
                (PolicyStatus.ACTIVE.value,),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError("No active policy version exists")
            bundle = self._row_to_bundle(row)
            self._active_cache = bundle
            return bundle

    def get_policy_version(self, version: int) -> PolicyBundle:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM policy_versions WHERE version = ?", (int(version),)
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Policy version {version} not found")
            return self._row_to_bundle(row)

    def list_policy_versions(self) -> list[PolicyBundle]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM policy_versions ORDER BY version ASC"
            ).fetchall()
            return [self._row_to_bundle(r) for r in rows]

    def publish_policy(
        self,
        expected_version: int,
        patch: dict[str, Any],
        actor: str = "engineer",
        canary: bool = False,
        reason: str = "",
    ) -> PolicyBundle:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self.get_active_policy()
                if active.version != expected_version:
                    raise PolicyVersionConflictError(expected_version, active.version)
                max_row = self._conn.execute(
                    "SELECT MAX(version) AS mv FROM policy_versions"
                ).fetchone()
                next_ver = int(max_row["mv"]) + 1
                merged_payload = _deep_merge(active.payload_dict(), patch)
                now = time.time()
                status = PolicyStatus.CANARY if canary else PolicyStatus.ACTIVE
                bundle = PolicyBundle.from_payload(
                    version=next_ver,
                    status=status,
                    parent_version=active.version,
                    effective_from_ts=now,
                    payload=merged_payload,
                )
                purged = 0
                if not canary:
                    self._conn.execute(
                        "UPDATE policy_versions SET status = ? WHERE version = ?",
                        (PolicyStatus.SUPERSEDED.value, active.version),
                    )
                    purged = self._purge_stale_checkpoints_tx(bundle.version, bundle.policy_hash)
                self._insert_policy_row(bundle, now)
                self._insert_event(
                    "PUBLISH_CANARY" if canary else "PUBLISH_ACTIVE",
                    actor,
                    bundle.version,
                    {
                        "parent_version": active.version,
                        "policy_hash": bundle.policy_hash,
                        "purged_checkpoints": purged,
                        "reason": reason,
                    },
                    now,
                )
                self._conn.execute("COMMIT")
                if canary:
                    self._canary_cache = bundle
                else:
                    self._active_cache = bundle
                return bundle
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def promote_canary(
        self, expected_active_version: int, canary_version: int, actor: str = "engineer"
    ) -> PolicyBundle:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self.get_active_policy()
                if active.version != expected_active_version:
                    raise PolicyVersionConflictError(expected_active_version, active.version)
                canary = self.get_policy_version(canary_version)
                if canary.status != PolicyStatus.CANARY:
                    raise ValueError(f"Policy version {canary_version} is not in CANARY state")
                now = time.time()
                self._conn.execute(
                    "UPDATE policy_versions SET status = ? WHERE version = ?",
                    (PolicyStatus.SUPERSEDED.value, active.version),
                )
                self._conn.execute(
                    "UPDATE policy_versions SET status = ?, effective_from_ts = ? WHERE version = ?",
                    (PolicyStatus.ACTIVE.value, now, canary.version),
                )
                purged = self._purge_stale_checkpoints_tx(canary.version, canary.policy_hash)
                self._insert_event(
                    "PROMOTE_CANARY",
                    actor,
                    canary.version,
                    {"previous_active": active.version, "purged_checkpoints": purged},
                    now,
                )
                self._conn.execute("COMMIT")
                promoted = self.get_policy_version(canary.version)
                self._active_cache = promoted
                self._canary_cache = None
                return promoted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "engineer",
        reason: str = "",
    ) -> tuple[PolicyBundle, int]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self.get_active_policy()
                if active.version != expected_version:
                    raise PolicyVersionConflictError(expected_version, active.version)
                target = self.get_policy_version(target_version)
                max_row = self._conn.execute(
                    "SELECT MAX(version) AS mv FROM policy_versions"
                ).fetchone()
                next_ver = int(max_row["mv"]) + 1
                now = time.time()
                restored = PolicyBundle.from_payload(
                    version=next_ver,
                    status=PolicyStatus.ACTIVE,
                    parent_version=target.version,
                    effective_from_ts=now,
                    payload=target.payload_dict(),
                )
                self._conn.execute(
                    "UPDATE policy_versions SET status = ? WHERE version = ?",
                    (PolicyStatus.ROLLED_BACK.value, active.version),
                )
                self._insert_policy_row(restored, now)
                purged = self._purge_stale_checkpoints_tx(restored.version, restored.policy_hash)
                self._insert_event(
                    "ROLLBACK",
                    actor,
                    restored.version,
                    {
                        "rolled_back_version": active.version,
                        "restored_from_version": target.version,
                        "policy_hash": restored.policy_hash,
                        "purged_checkpoints": purged,
                        "reason": reason,
                    },
                    now,
                )
                self._conn.execute("COMMIT")
                self._active_cache = restored
                self._canary_cache = None
                return restored, purged
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _purge_stale_checkpoints_tx(self, active_version: int, active_hash: str) -> int:
        cur = self._conn.execute(
            "DELETE FROM drift_checkpoints WHERE policy_version != ? OR policy_hash != ?",
            (int(active_version), active_hash),
        )
        return int(cur.rowcount)

    def purge_stale_drift_checkpoints(self, active_version: int, active_hash: str) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                deleted = self._purge_stale_checkpoints_tx(active_version, active_hash)
                self._conn.execute("COMMIT")
                return deleted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def save_drift_checkpoint(self, checkpoint: DriftCheckpoint) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO drift_checkpoints(
                        lot_id, policy_version, policy_hash, last_event_ts,
                        window_count, consecutive_alerts, state_json, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint.lot_id,
                        checkpoint.policy_version,
                        checkpoint.policy_hash,
                        checkpoint.last_event_ts,
                        checkpoint.window_count,
                        checkpoint.consecutive_alerts,
                        json.dumps(checkpoint.state, sort_keys=True),
                        checkpoint.updated_ts,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def load_drift_checkpoint(
        self, lot_id: str, policy_version: int, policy_hash: str
    ) -> DriftCheckpoint | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM drift_checkpoints
                WHERE lot_id = ? AND policy_version = ? AND policy_hash = ?
                """,
                (lot_id, int(policy_version), policy_hash),
            ).fetchone()
            if row is None:
                return None
            return DriftCheckpoint(
                lot_id=str(row["lot_id"]),
                policy_version=int(row["policy_version"]),
                policy_hash=str(row["policy_hash"]),
                last_event_ts=float(row["last_event_ts"]),
                window_count=int(row["window_count"]),
                consecutive_alerts=int(row["consecutive_alerts"]),
                state=json.loads(row["state_json"]),
                updated_ts=float(row["updated_ts"]),
            )

    def record_decision_snapshot(
        self, snapshot: DecisionSnapshot
    ) -> tuple[DecisionSnapshot, bool]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM decision_snapshots WHERE idempotency_key = ?",
                    (snapshot.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._row_to_snapshot(existing), False
                now = snapshot.created_ts or time.time()
                self._conn.execute(
                    """
                    INSERT INTO decision_snapshots(
                        idempotency_key, lot_id, wafer_id, event_ts, policy_version,
                        policy_hash, action, calibrated_defect_prob, ipw_yield_est,
                        raw_yield_est, drift_level, is_ood, reason_codes_json,
                        evidence_json, retracted, created_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot.idempotency_key,
                        snapshot.lot_id,
                        snapshot.wafer_id,
                        snapshot.event_ts,
                        snapshot.policy_version,
                        snapshot.policy_hash,
                        snapshot.action,
                        snapshot.calibrated_defect_prob,
                        snapshot.ipw_yield_est,
                        snapshot.raw_yield_est,
                        snapshot.drift_level,
                        1 if snapshot.is_ood else 0,
                        json.dumps(list(snapshot.reason_codes)),
                        json.dumps(snapshot.evidence, sort_keys=True),
                        1 if snapshot.retracted else 0,
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
                created = replace(snapshot, created_ts=now)
                return created, True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def upsert_decision_snapshot(
        self, snapshot: DecisionSnapshot, job_id: str, replay_seq: int
    ) -> tuple[DecisionSnapshot, bool]:
        """Insert or replace the active decision for an idempotency key during replay.

        Rows written by a replay carry ``superseded_by_job IS NULL`` so they form
        the new effective ledger, while the pre-replay row (same key) is replaced.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT idempotency_key FROM decision_snapshots WHERE idempotency_key = ?",
                    (snapshot.idempotency_key,),
                ).fetchone()
                now = snapshot.created_ts or time.time()
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO decision_snapshots(
                        idempotency_key, lot_id, wafer_id, event_ts, policy_version,
                        policy_hash, action, calibrated_defect_prob, ipw_yield_est,
                        raw_yield_est, drift_level, is_ood, reason_codes_json,
                        evidence_json, retracted, created_ts, superseded_by_job, replay_seq
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        snapshot.idempotency_key,
                        snapshot.lot_id,
                        snapshot.wafer_id,
                        snapshot.event_ts,
                        snapshot.policy_version,
                        snapshot.policy_hash,
                        snapshot.action,
                        snapshot.calibrated_defect_prob,
                        snapshot.ipw_yield_est,
                        snapshot.raw_yield_est,
                        snapshot.drift_level,
                        1 if snapshot.is_ood else 0,
                        json.dumps(list(snapshot.reason_codes)),
                        json.dumps(snapshot.evidence, sort_keys=True),
                        1 if snapshot.retracted else 0,
                        now,
                        int(replay_seq),
                    ),
                )
                self._conn.execute("COMMIT")
                return replace(snapshot, created_ts=now), existing is None
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_wafer_retracted(self, lot_id: str, wafer_id: str, reason: str = "") -> int:
        with self._lock:
            now = time.time()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    UPDATE decision_snapshots
                    SET retracted = 1
                    WHERE lot_id = ? AND wafer_id = ? AND retracted = 0
                    """,
                    (lot_id, wafer_id),
                )
                affected = int(cur.rowcount)
                self._insert_event(
                    "WAFER_RETRACTED",
                    "system",
                    None,
                    {"lot_id": lot_id, "wafer_id": wafer_id, "affected": affected, "reason": reason},
                    now,
                )
                self._conn.execute("COMMIT")
                return affected
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> DecisionSnapshot:
        return DecisionSnapshot(
            idempotency_key=str(row["idempotency_key"]),
            lot_id=str(row["lot_id"]),
            wafer_id=str(row["wafer_id"]),
            event_ts=float(row["event_ts"]),
            policy_version=int(row["policy_version"]),
            policy_hash=str(row["policy_hash"]),
            action=str(row["action"]),
            calibrated_defect_prob=float(row["calibrated_defect_prob"]),
            ipw_yield_est=float(row["ipw_yield_est"]),
            raw_yield_est=float(row["raw_yield_est"]),
            drift_level=str(row["drift_level"]),
            is_ood=bool(row["is_ood"]),
            reason_codes=tuple(json.loads(row["reason_codes_json"])),
            evidence=json.loads(row["evidence_json"]),
            retracted=bool(row["retracted"]),
            created_ts=float(row["created_ts"]),
        )

    def list_decisions(
        self,
        lot_id: str | None = None,
        include_retracted: bool = False,
        limit: int = 100,
    ) -> list[DecisionSnapshot]:
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []
            if lot_id is not None:
                clauses.append("lot_id = ?")
                params.append(lot_id)
            if not include_retracted:
                clauses.append("retracted = 0")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(int(limit))
            rows = self._conn.execute(
                f"SELECT * FROM decision_snapshots {where} ORDER BY event_ts ASC, created_ts ASC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def list_policy_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM policy_events ORDER BY event_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [
                {
                    "event_id": int(r["event_id"]),
                    "event_type": str(r["event_type"]),
                    "actor": str(r["actor"]),
                    "policy_version": r["policy_version"],
                    "detail": json.loads(r["detail_json"]),
                    "created_ts": float(r["created_ts"]),
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Wafer feature snapshots (deterministic replay inputs)
    # ------------------------------------------------------------------
    def save_wafer_feature_snapshot(self, snapshot: WaferFeatureSnapshot) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                now = snapshot.created_ts or time.time()
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO wafer_feature_snapshots(
                        lot_id, wafer_id, event_ts, policy_version, policy_hash,
                        state_json, retracted, created_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        snapshot.lot_id,
                        snapshot.wafer_id,
                        snapshot.event_ts,
                        snapshot.policy_version,
                        snapshot.policy_hash,
                        json.dumps(snapshot.to_state_dict(), sort_keys=True),
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_feature_snapshot(row: sqlite3.Row) -> WaferFeatureSnapshot:
        return WaferFeatureSnapshot.from_state_dict(json.loads(row["state_json"]))

    def get_wafer_feature_snapshot(
        self, lot_id: str, wafer_id: str
    ) -> WaferFeatureSnapshot | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM wafer_feature_snapshots WHERE lot_id = ? AND wafer_id = ?",
                (lot_id, wafer_id),
            ).fetchone()
            return None if row is None else self._row_to_feature_snapshot(row)

    def list_wafer_feature_snapshots(
        self, lot_id: str, include_retracted: bool = False
    ) -> list[WaferFeatureSnapshot]:
        with self._lock:
            sql = (
                "SELECT * FROM wafer_feature_snapshots WHERE lot_id = ?"
                + ("" if include_retracted else " AND retracted = 0")
                + " ORDER BY event_ts ASC, wafer_id ASC"
            )
            rows = self._conn.execute(sql, (lot_id,)).fetchall()
            return [self._row_to_feature_snapshot(r) for r in rows]

    def mark_feature_snapshot_retracted(self, lot_id: str, wafer_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE wafer_feature_snapshots SET retracted = 1 WHERE lot_id = ? AND wafer_id = ?",
                (lot_id, wafer_id),
            )

    # ------------------------------------------------------------------
    # Idempotent withdrawal registry: repeated withdrawal applies once
    # ------------------------------------------------------------------
    def register_withdrawal(
        self, lot_id: str, wafer_id: str, job_id: str, reason: str
    ) -> tuple[bool, str | None]:
        """Return ``(is_new, existing_job_id)``.

        A second withdrawal of the same wafer is a no-op that returns the job id
        created by the first withdrawal, so it can never take effect twice.
        """
        with self._lock:
            existing = self._conn.execute(
                "SELECT job_id FROM wafer_withdrawals WHERE lot_id = ? AND wafer_id = ?",
                (lot_id, wafer_id),
            ).fetchone()
            if existing is not None:
                return False, str(existing["job_id"])
            self._conn.execute(
                "INSERT INTO wafer_withdrawals(lot_id, wafer_id, job_id, reason, created_ts) "
                "VALUES (?, ?, ?, ?, ?)",
                (lot_id, wafer_id, job_id, reason, time.time()),
            )
            return True, None

    def list_withdrawals(self, lot_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM wafer_withdrawals WHERE lot_id = ? ORDER BY created_ts ASC",
                (lot_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Replay gate state (which wafers are provisionally held during replay)
    # ------------------------------------------------------------------
    def upsert_gate(
        self, lot_id: str, wafer_id: str, job_id: str, gate_status: WaferGateStatus
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO replay_gates(lot_id, wafer_id, job_id, gate_status, updated_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (lot_id, wafer_id, job_id, gate_status.value, time.time()),
            )

    def get_gate_status(self, lot_id: str, wafer_id: str) -> WaferGateStatus | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT gate_status FROM replay_gates WHERE lot_id = ? AND wafer_id = ?",
                (lot_id, wafer_id),
            ).fetchone()
            return None if row is None else WaferGateStatus(str(row["gate_status"]))

    def list_gates(self, lot_id: str) -> dict[str, WaferGateStatus]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT wafer_id, gate_status FROM replay_gates WHERE lot_id = ?",
                (lot_id,),
            ).fetchall()
            return {str(r["wafer_id"]): WaferGateStatus(str(r["gate_status"])) for r in rows}

    def clear_lot_gates(self, lot_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM replay_gates WHERE lot_id = ?", (lot_id,))

    def clear_finalized_gates(self, lot_id: str) -> None:
        """Clear resolved gates but keep version-mismatch gates pending re-evaluation."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM replay_gates WHERE lot_id = ? AND gate_status != ?",
                (lot_id, WaferGateStatus.SKIPPED_VERSION_MISMATCH.value),
            )

    # ------------------------------------------------------------------
    # Replay jobs (resumable) and decision supersession
    # ------------------------------------------------------------------
    def save_replay_job(self, job: ReplayJob) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO replay_jobs(
                        job_id, lot_id, withdrawn_wafer_id, withdrawn_event_ts,
                        policy_version, policy_hash, status, recalculate_from_ts,
                        last_processed_ts, replay_seq, processed_json, held_json,
                        superseded_decision_count, created_ts, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.job_id,
                        job.lot_id,
                        job.withdrawn_wafer_id,
                        job.withdrawn_event_ts,
                        job.policy_version,
                        job.policy_hash,
                        job.status.value,
                        job.recalculate_from_ts,
                        job.last_processed_ts,
                        job.replay_seq,
                        json.dumps(list(job.processed_wafer_ids)),
                        json.dumps(list(job.held_wafer_ids)),
                        job.superseded_decision_count,
                        job.created_ts,
                        job.updated_ts,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_replay_job(row: sqlite3.Row) -> ReplayJob:
        return ReplayJob(
            job_id=str(row["job_id"]),
            lot_id=str(row["lot_id"]),
            withdrawn_wafer_id=str(row["withdrawn_wafer_id"]),
            withdrawn_event_ts=float(row["withdrawn_event_ts"]),
            policy_version=int(row["policy_version"]),
            policy_hash=str(row["policy_hash"]),
            status=ReplayJobStatus(str(row["status"])),
            recalculate_from_ts=float(row["recalculate_from_ts"]),
            last_processed_ts=float(row["last_processed_ts"]),
            processed_wafer_ids=tuple(json.loads(row["processed_json"])),
            held_wafer_ids=tuple(json.loads(row["held_json"])),
            superseded_decision_count=int(row["superseded_decision_count"]),
            replay_seq=int(row["replay_seq"]),
            created_ts=float(row["created_ts"]),
            updated_ts=float(row["updated_ts"]),
        )

    def get_replay_job(self, job_id: str) -> ReplayJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM replay_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return None if row is None else self._row_to_replay_job(row)

    def list_replay_jobs(
        self, lot_id: str | None = None, status: ReplayJobStatus | None = None
    ) -> list[ReplayJob]:
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []
            if lot_id is not None:
                clauses.append("lot_id = ?")
                params.append(lot_id)
            if status is not None:
                clauses.append("status = ?")
                params.append(status.value)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM replay_jobs {where} ORDER BY created_ts ASC", params
            ).fetchall()
            return [self._row_to_replay_job(r) for r in rows]

    def get_latest_replay_job(self, lot_id: str) -> ReplayJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM replay_jobs WHERE lot_id = ? ORDER BY created_ts DESC LIMIT 1",
                (lot_id,),
            ).fetchone()
            return None if row is None else self._row_to_replay_job(row)

    def supersede_lot_decisions_for_job(
        self, lot_id: str, job_id: str, replay_seq: int, boundary_ts: float
    ) -> int:
        """Mark currently-active decisions at/after the withdrawal boundary stale.

        Decisions strictly earlier than the withdrawn wafer are causally
        unaffected and deliberately keep their original verdict.
        """
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE decision_snapshots
                SET superseded_by_job = ?, replay_seq = ?
                WHERE lot_id = ? AND retracted = 0 AND superseded_by_job IS NULL
                  AND event_ts >= ?
                """,
                (job_id, int(replay_seq), lot_id, float(boundary_ts)),
            )
            return int(cur.rowcount)

    def list_active_decisions(
        self, lot_id: str, limit: int = 10000
    ) -> list[DecisionSnapshot]:
        """Current effective decisions: not retracted and not superseded by a replay."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM decision_snapshots
                WHERE lot_id = ? AND retracted = 0 AND superseded_by_job IS NULL
                ORDER BY event_ts ASC, created_ts ASC LIMIT ?
                """,
                (lot_id, int(limit)),
            ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def wal_mode_status(self) -> dict[str, Any]:
        with self._lock:
            mode = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            return {
                "journal_mode": str(mode),
                "db_exists": self.db_path.is_file(),
                "db_size_bytes": os.path.getsize(self.db_path) if self.db_path.is_file() else 0,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
