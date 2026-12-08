"""Command-line entrypoint for wafer_probe_stat (demo, bench, fuzz, serve)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence

from wafer_probe_stat.coordinator import WaferProbeCoordinator
from wafer_probe_stat.http_api import create_server


def default_data_dir() -> str:
    return os.environ.get("DATA_DIR") or os.path.join(
        tempfile.gettempdir(), "wafer_probe_stat"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wafer_probe_stat",
        description="Online spatial yield monitoring and blindspot debiasing for wafer probe streams.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end wafer probe monitoring demonstration")
    p_demo.add_argument("--data-dir", default=None, help="Directory for SQLite WAL state")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=600, help="Number of wafers to evaluate")
    p_bench.add_argument("--data-dir", default=None, help="Directory for SQLite WAL state")

    p_fuzz = sub.add_parser("fuzz", help="Run randomized boundary and consistency checks")
    p_fuzz.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    p_fuzz.add_argument("--iterations", type=int, default=40, help="Number of randomized rounds")
    p_fuzz.add_argument("--data-dir", default=None, help="Directory for SQLite WAL state")

    p_replay = sub.add_parser(
        "replay-check",
        help="Verify out-of-order causal replay matches full recompute within time/memory budget",
    )
    p_replay.add_argument("--wafers", type=int, default=30, help="Wafers in the synthetic lot")
    p_replay.add_argument("--seed", type=int, default=20261208, help="Deterministic random seed")
    p_replay.add_argument("--data-dir", default=None, help="Directory for SQLite WAL state")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port number")
    p_serve.add_argument("--data-dir", default=None, help="Directory for SQLite WAL state")
    return parser


def _run_with_coordinator(explicit_dir: str | None, callback) -> dict:
    if explicit_dir:
        coord = WaferProbeCoordinator(data_dir=Path(explicit_dir))
        try:
            return callback(coord)
        finally:
            coord.close()
    base = Path(default_data_dir())
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run_", dir=str(base)) as tmp_dir:
        coord = WaferProbeCoordinator(data_dir=Path(tmp_dir))
        try:
            return callback(coord)
        finally:
            coord.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        res = _run_with_coordinator(args.data_dir, lambda c: c.run_demo())
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "bench":
        res = _run_with_coordinator(args.data_dir, lambda c: c.run_bench(items=args.items))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "fuzz":
        res = _run_with_coordinator(
            args.data_dir, lambda c: c.run_fuzz(seed=args.seed, iterations=args.iterations)
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "replay-check":
        res = _run_with_coordinator(
            args.data_dir, lambda c: c.run_replay_check(wafers=args.wafers, seed=args.seed)
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.command == "serve":
        target_dir = args.data_dir or default_data_dir()
        server, coord = create_server(host=args.host, port=args.port, data_dir=target_dir)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
