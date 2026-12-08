"""Integration tests for CLI subcommands and live ThreadingHTTPServer endpoints."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wafer_probe_stat.cli import main as cli_main
from wafer_probe_stat.http_api import create_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name) / "srv_data"
        self.server, self.coordinator = create_server("127.0.0.1", 0, self.data_dir)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self.coordinator.close()
        self._tmp.cleanup()

    def _http_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_cli_demo_returns_ok_json(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir, patch("sys.stdout", buf):
            code = cli_main(["demo", "--data-dir", tmp_dir])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["decisions"]), 3)
        self.assertEqual(payload["policy_transition"]["rolled_back_version"], 3)

    def test_cli_bench_completes_under_budget_with_memory_stats(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir, patch("sys.stdout", buf):
            code = cli_main(["bench", "--items", "120", "--data-dir", tmp_dir])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["items"], 120)
        self.assertLess(payload["wall_time_sec"], 5.0)
        self.assertGreater(payload["memory_kb"]["peak"], 0.0)
        self.assertGreater(payload["latency_ms"]["p95"], 0.0)

    def test_cli_fuzz_passes_all_invariants(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir, patch("sys.stdout", buf):
            code = cli_main(["fuzz", "--seed", "42", "--iterations", "20", "--data-dir", tmp_dir])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["invariant_failures"], 0)
        self.assertEqual(payload["checks"]["extreme_logit_checks"], 20)
        self.assertGreater(payload["checks"]["stuck_dies_quarantined"], 0)

    def test_http_healthz_and_routes_endpoints(self) -> None:
        status_h, health = self._http_json("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["active_policy_version"], 1)
        self.assertEqual(health["wal"]["journal_mode"].lower(), "wal")

        status_r, routes = self._http_json("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/wafers/evaluate", paths)
        self.assertIn("/api/v1/policies/publish", paths)
        self.assertIn("/api/v1/policies/rollback", paths)

    def test_http_wafer_evaluate_summary_and_withdraw_workflow(self) -> None:
        eval_body = {
            "lot_id": "LOT-HTTP-01",
            "wafer_id": "W-HTTP-01",
            "event_ts": "2026-12-08T10:00:00+08:00",
            "site_head_id": "HEAD_0",
            "dies": [
                {"die_id": f"C{i}", "ring": "center", "passed": True, "channels": {"vth": 0.422, "iddq": 8.6, "rds": 42.1}, "units": {"vth": "V"}}
                for i in range(6)
            ]
            + [
                {"die_id": f"M{i}", "ring": "mid_ring", "passed": True, "channels": {"vth": 424.0, "iddq": 9.1, "rds": 43.0}}
                for i in range(4)
            ]
            + [
                {"die_id": f"O{i}", "ring": "outer_ring", "passed": True, "channels": {"vth": 429.0, "iddq": 10.3, "rds": 45.0}}
                for i in range(4)
            ]
            + [
                {"die_id": f"E{i}", "ring": "edge_bevel", "passed": True, "channels": {"vth": 437.0, "iddq": 12.1, "rds": 48.0}}
                for i in range(4)
            ],
        }
        code, res = self._http_json("POST", "/api/v1/wafers/evaluate", eval_body)
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertEqual(res["decision"]["action"], "RELEASE")

        code_s, summary = self._http_json("GET", "/api/v1/lots/LOT-HTTP-01/summary")
        self.assertEqual(code_s, 200)
        self.assertEqual(summary["active_decision_count"], 1)

        code_d, decs = self._http_json("GET", "/api/v1/decisions?lot_id=LOT-HTTP-01")
        self.assertEqual(code_d, 200)
        self.assertEqual(decs["count"], 1)

        code_w, wd = self._http_json(
            "POST", "/api/v1/wafers/withdraw", {"lot_id": "LOT-HTTP-01", "wafer_id": "W-HTTP-01", "reason": "re-probe"}
        )
        self.assertEqual(code_w, 200)
        self.assertEqual(wd["retracted_snapshots"], 1)
        self.assertEqual(wd["updated_drift"]["drift_level"], "EMPTY_WINDOW")

    def _healthy_wafer(self, lot_id: str, wafer_id: str, ts: str) -> dict:
        return {
            "lot_id": lot_id,
            "wafer_id": wafer_id,
            "event_ts": ts,
            "site_head_id": "HEAD_0",
            "dies": [
                {"die_id": f"{wafer_id}-C{i}", "ring": "center", "passed": True,
                 "channels": {"vth": 0.422, "iddq": 8.6, "rds": 42.1}, "units": {"vth": "V"}}
                for i in range(8)
            ]
            + [
                {"die_id": f"{wafer_id}-E{i}", "ring": "edge_bevel", "passed": True,
                 "channels": {"vth": 437.0, "iddq": 12.1, "rds": 48.0}}
                for i in range(6)
            ],
        }

    def _bad_wafer(self, lot_id: str, wafer_id: str, ts: str) -> dict:
        body = self._healthy_wafer(lot_id, wafer_id, ts)
        for die in body["dies"]:
            die["passed"] = False
        return body

    def test_http_withdraw_replay_release_manifest_and_idempotency(self) -> None:
        lot_id = "LOT-RPL-HTTP"
        for i in range(5):
            body = (
                self._bad_wafer(lot_id, "W-BAD", "2026-12-08T10:02:00+08:00")
                if i == 2
                else self._healthy_wafer(lot_id, f"W-{i}", f"2026-12-08T10:0{i}:00+08:00")
            )
            code, res = self._http_json("POST", "/api/v1/wafers/evaluate", body)
            self.assertEqual(code, 200)

        code_m, manifest_before = self._http_json(
            "GET", f"/api/v1/lots/{lot_id}/release-manifest"
        )
        self.assertEqual(code_m, 200)
        self.assertTrue(manifest_before["ok"])

        code_w, wd = self._http_json(
            "POST", "/api/v1/wafers/withdraw",
            {"lot_id": lot_id, "wafer_id": "W-BAD", "reason": "probe mis-seat"},
        )
        self.assertEqual(code_w, 200)
        self.assertFalse(wd["idempotent"])
        self.assertEqual(wd["replay"]["status"], "COMPLETED")
        self.assertIn("hold_plan", wd)

        # Repeated withdrawal is idempotent and returns the same replay job.
        code_w2, wd2 = self._http_json(
            "POST", "/api/v1/wafers/withdraw",
            {"lot_id": lot_id, "wafer_id": "W-BAD", "reason": "again"},
        )
        self.assertEqual(code_w2, 200)
        self.assertTrue(wd2["idempotent"])
        self.assertEqual(wd["job_id"], wd2["job_id"])

        # The manifest no longer offers the withdrawn wafer.
        _, manifest_after = self._http_json(
            "GET", f"/api/v1/lots/{lot_id}/release-manifest"
        )
        entry_ids = {e["wafer_id"] for e in manifest_after["manifest"]["entries"]}
        self.assertNotIn("W-BAD", entry_ids)
        self.assertIn("W-BAD", manifest_after["manifest"]["withdrawn_wafer_ids"])

        # Replay jobs are queryable and the lot summary embeds the manifest.
        code_j, jobs = self._http_json("GET", f"/api/v1/lots/{lot_id}/replay/jobs")
        self.assertEqual(code_j, 200)
        self.assertEqual(len(jobs["jobs"]), 1)

        code_s, summary = self._http_json("GET", f"/api/v1/lots/{lot_id}/summary")
        self.assertEqual(code_s, 200)
        self.assertIn("release_manifest", summary)
        self.assertEqual(
            summary["release_manifest"]["withdrawn_wafer_ids"], ["W-BAD"]
        )

    def test_http_resumable_replay_via_step_budget(self) -> None:
        lot_id = "LOT-RESUME-HTTP"
        for i in range(8):
            body = (
                self._bad_wafer(lot_id, "W-BAD", "2026-12-08T10:01:00+08:00")
                if i == 1
                else self._healthy_wafer(lot_id, f"W-{i}", f"2026-12-08T11:0{i}:00+08:00")
            )
            self._http_json("POST", "/api/v1/wafers/evaluate", body)

        # Register via withdraw but force chunked resume through the resume endpoint.
        code_w, wd = self._http_json(
            "POST", "/api/v1/wafers/withdraw",
            {"lot_id": lot_id, "wafer_id": "W-BAD", "reason": "bad"},
        )
        self.assertEqual(code_w, 200)
        job_id = wd["job_id"]
        statuses = set()
        for _ in range(8):
            code_r, resume = self._http_json(
                "POST", f"/api/v1/lots/{lot_id}/replay/resume",
                {"job_id": job_id, "step_budget": 2},
            )
            self.assertEqual(code_r, 200)
            statuses.add(resume["replay"]["status"])
            if resume["replay"]["completed"]:
                break
        self.assertIn("COMPLETED", statuses)

    def test_http_policy_publish_conflict_and_rollback(self) -> None:
        code_p, pub = self._http_json(
            "POST",
            "/api/v1/policies/publish",
            {"expected_version": 1, "patch": {"calibration": {"temperature": 1.9}}, "actor": "test"},
        )
        self.assertEqual(code_p, 200)
        self.assertEqual(pub["policy"]["version"], 2)

        # Submitting stale expected_version=1 must return 409 Conflict
        code_c, conflict = self._http_json(
            "POST",
            "/api/v1/policies/publish",
            {"expected_version": 1, "patch": {"calibration": {"temperature": 2.1}}},
        )
        self.assertEqual(code_c, 409)
        self.assertEqual(conflict["code"], "VERSION_CONFLICT")

        code_rb, rb = self._http_json(
            "POST",
            "/api/v1/policies/rollback",
            {"expected_version": 2, "target_version": 1, "actor": "test", "reason": "revert"},
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["policy"]["version"], 3)
        self.assertAlmostEqual(rb["policy"]["calibration"]["temperature"], 1.35, places=6)


if __name__ == "__main__":
    unittest.main()
