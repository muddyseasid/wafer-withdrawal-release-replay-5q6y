"""Standard-library ThreadingHTTPServer API exposing wafer probe monitoring and policy controls."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from wafer_probe_stat.coordinator import WaferProbeCoordinator
from wafer_probe_stat.fab_policy_wal import PolicyNotFoundError, PolicyVersionConflictError

ROUTE_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL health check"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/v1/policies/active", "summary": "Fetch active or canary probe policy"},
    {"method": "GET", "path": "/api/v1/policies/versions", "summary": "List all stored policy versions"},
    {"method": "POST", "path": "/api/v1/policies/publish", "summary": "Publish new policy version with optimistic lock"},
    {"method": "POST", "path": "/api/v1/policies/rollback", "summary": "Rollback policy version and clear stale drift state"},
    {"method": "POST", "path": "/api/v1/wafers/evaluate", "summary": "Evaluate wafer probe stream and persist disposition"},
    {"method": "POST", "path": "/api/v1/wafers/withdraw", "summary": "Withdraw late or erroneous wafer and replay lot drift"},
    {"method": "POST", "path": "/api/v1/lots/<lot_id>/replay/resume", "summary": "Resume an interrupted causal replay job"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/replay/jobs", "summary": "List causal replay jobs for a lot"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/release-manifest", "summary": "List wafers still releasable after withdrawals"},
    {"method": "GET", "path": "/api/v1/lots/<lot_id>/summary", "summary": "Fetch causal lot drift and decision summary"},
    {"method": "GET", "path": "/api/v1/decisions", "summary": "Query persisted idempotent wafer decision ledger"},
]


class WaferProbeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        coordinator: WaferProbeCoordinator,
    ) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, WaferProbeRequestHandler)


class WaferProbeRequestHandler(BaseHTTPRequestHandler):
    server: WaferProbeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 4 * 1024 * 1024:
            raise ValueError("Payload exceeds 4MB limit")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)
        coord = self.server.coordinator

        try:
            if path == "/healthz":
                active = coord.policy_store.get_active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "wafer_probe_stat",
                        "active_policy_version": active.version,
                        "active_policy_hash": active.policy_hash,
                        "wal": coord.policy_store.wal_mode_status(),
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"ok": True, "routes": ROUTE_SPEC})
                return

            if path == "/api/v1/policies/active":
                prefer_canary = qs.get("canary", ["0"])[0] in {"1", "true", "True"}
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "policy": coord.get_active_policy(prefer_canary=prefer_canary)},
                )
                return

            if path == "/api/v1/policies/versions":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "versions": coord.list_policy_versions()},
                )
                return

            if path == "/api/v1/decisions":
                lot_id = qs.get("lot_id", [None])[0]
                include_retracted = qs.get("include_retracted", ["0"])[0] in {"1", "true", "True"}
                limit = int(qs.get("limit", ["100"])[0])
                items = coord.list_decisions(
                    lot_id=lot_id, include_retracted=include_retracted, limit=limit
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "count": len(items), "decisions": items})
                return

            if path.startswith("/api/v1/lots/") and path.endswith("/summary"):
                parts = path.split("/")
                if len(parts) == 6 and parts[4]:
                    lot_id = parts[4]
                    as_of_raw = qs.get("as_of_ts", [None])[0]
                    summary = coord.get_lot_summary(lot_id=lot_id, as_of_ts=as_of_raw)
                    self._send_json(HTTPStatus.OK, summary)
                    return

            if path.startswith("/api/v1/lots/") and path.endswith("/release-manifest"):
                parts = path.split("/")
                if len(parts) == 6 and parts[4]:
                    lot_id = parts[4]
                    self._send_json(HTTPStatus.OK, coord.get_release_manifest(lot_id))
                    return

            if path.startswith("/api/v1/lots/") and path.endswith("/replay/jobs"):
                parts = path.split("/")
                if len(parts) == 7 and parts[4]:
                    lot_id = parts[4]
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "jobs": coord.list_replay_jobs(lot_id=lot_id)},
                    )
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except (ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        coord = self.server.coordinator

        try:
            body = self._read_json_body()
            if path == "/api/v1/wafers/evaluate":
                prefer_canary = bool(body.get("prefer_canary", False))
                result = coord.evaluate_wafer(body, prefer_canary=prefer_canary)
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/wafers/withdraw":
                lot_id = str(body["lot_id"])
                wafer_id = str(body["wafer_id"])
                reason = str(body.get("reason", ""))
                result = coord.withdraw_wafer(lot_id=lot_id, wafer_id=wafer_id, reason=reason)
                self._send_json(HTTPStatus.OK, result)
                return

            if path.endswith("/replay/resume") and path.startswith("/api/v1/lots/"):
                parts = path.split("/")
                if len(parts) == 7 and parts[4]:
                    lot_id = parts[4]
                    job_id = str(body.get("job_id", ""))
                    if not job_id:
                        jobs = coord.list_replay_jobs(lot_id=lot_id)
                        open_jobs = [j for j in jobs if j["status"] != "COMPLETED"]
                        if not open_jobs:
                            raise KeyError(f"No resumable replay job for lot {lot_id}")
                        job_id = open_jobs[0]["job_id"]
                    step_budget = body.get("step_budget")
                    result = coord.resume_replay(
                        job_id, step_budget=None if step_budget is None else int(step_budget)
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

            if path == "/api/v1/policies/publish":
                expected_version = int(body["expected_version"])
                patch = body.get("patch") or {}
                if not isinstance(patch, dict):
                    raise ValueError("'patch' must be a JSON object")
                actor = str(body.get("actor", "api_client"))
                canary = bool(body.get("canary", False))
                reason = str(body.get("reason", ""))
                res = coord.publish_policy(
                    expected_version=expected_version,
                    patch=patch,
                    actor=actor,
                    canary=canary,
                    reason=reason,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            if path == "/api/v1/policies/rollback":
                expected_version = int(body["expected_version"])
                target_version = int(body["target_version"])
                actor = str(body.get("actor", "api_client"))
                reason = str(body.get("reason", ""))
                res = coord.rollback_policy(
                    expected_version=expected_version,
                    target_version=target_version,
                    actor=actor,
                    reason=reason,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except PolicyVersionConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "ok": False,
                    "code": "VERSION_CONFLICT",
                    "error": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_server(
    host: str,
    port: int,
    data_dir: str | Path,
    config_path: str | Path | None = None,
) -> tuple[WaferProbeHTTPServer, WaferProbeCoordinator]:
    coordinator = WaferProbeCoordinator(data_dir=data_dir, config_path=config_path)
    server = WaferProbeHTTPServer((host, int(port)), coordinator)
    return server, coordinator
