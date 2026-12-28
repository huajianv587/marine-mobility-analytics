"""Unified command-line interface: ``marine-mobility <command>``.

Subcommands delegate to the analysis scripts (which remain runnable
directly) and add structured logging plus JSON config support for the
v2 pipeline. Examples::

    marine-mobility info
    marine-mobility download --date 2024-06-15 --modulus 25
    marine-mobility real
    marine-mobility advanced --seed 42
    marine-mobility v2 --config config.example.json --log-level DEBUG
    marine-mobility cross-day --quick
    marine-mobility v12 --quick
    marine-mobility demo --synthetic
    marine-mobility demo --out flagged.csv
    marine-mobility test
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

__version__ = "1.2.0"
logger = logging.getLogger("marine_mobility")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S")


def _run_script(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, script, *extra]
    logger.info("running: %s", " ".join(cmd))
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marine-mobility",
        description="AIS vessel-trajectory analytics "
                    "(rules vs ML detectors; no anomaly ground truth -- "
                    "see README honest-limits section).")
    parser.add_argument("--version", action="version",
                        version=f"marine-mobility-analytics {__version__}")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="print version, data/results inventory")

    p = sub.add_parser("download", help="stream a DMA AIS daily sample")
    p.add_argument("--date", default="2024-06-15")
    p.add_argument("--modulus", type=int, default=25)

    p = sub.add_parser("real", help="real-data rules vs IsolationForest")
    p.add_argument("--sample", default=None)

    p = sub.add_parser("advanced", help="matched baselines + ablations")
    p.add_argument("--sample", default=None)
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("v2", help="extended features, HGB/autoencoder, "
                                  "vessel-group CV, statistical tests")
    p.add_argument("--sample", default=None)
    p.add_argument("--config", default=None,
                   help="JSON file with V2Config keys "
                        "(see config.example.json)")
    p.add_argument("--seed", type=int, default=None,
                   help="override config seed")
    p.add_argument("--quick", action="store_true",
                   help="smaller CV/injection sizes for a smoke run")

    p = sub.add_parser("cross-day",
                       help="second-day generalisation, stronger models, "
                            "calibration/conformal, latency profiling")
    p.add_argument("--sample-a", default=None)
    p.add_argument("--sample-b", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="smaller injection/latency sizes for a smoke run")

    p = sub.add_parser("v12",
                       help="sequence models, third-day (autumn) "
                            "generalisation, ablations, calibration, "
                            "error analysis, map figures")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=8,
                   help="sequence window (previous segments)")
    p.add_argument("--quick", action="store_true",
                   help="smaller injection/ablation sizes (smoke run)")

    p = sub.add_parser("demo",
                       help="score a sample with rules + IsolationForest "
                            "(or --synthetic for the no-data prototype)")
    p.add_argument("--sample", default=None,
                   help="DMA sample CSV (default: 2024-06-15 sample)")
    p.add_argument("--out", default=None,
                   help="write flagged segments to this CSV")
    p.add_argument("--synthetic", action="store_true",
                   help="run the synthetic prototype demo (no data needed)")
    p.add_argument("--seed", type=int, default=42)

    sub.add_parser("test", help="run the pytest suite")
    return parser


def _info() -> int:
    root = Path.cwd()
    print(f"marine-mobility-analytics {__version__}")
    for label, pattern in [("data samples", "data/aisdk-*-sample-*.csv"),
                           ("results", "results/*"),
                           ("figures", "figures/*")]:
        files = sorted(root.glob(pattern))
        print(f"{label}: {len(files)} file(s)")
        for f in files:
            print(f"  {f.relative_to(root)} ({f.stat().st_size:,} bytes)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    if args.command == "info":
        return _info()
    if args.command == "download":
        return _run_script("download_ais_sample.py",
                           ["--date", args.date,
                            "--modulus", str(args.modulus)])
    if args.command == "real":
        extra: list[str] = ["--sample", args.sample] if args.sample else []
        return _run_script("run_real_analysis.py", extra)
    if args.command == "advanced":
        extra = ["--seed", str(args.seed)]
        if args.sample:
            extra += ["--sample", args.sample]
        return _run_script("run_advanced_analysis.py", extra)
    if args.command == "v2":
        # Validate config here so CLI errors are early and clear; the
        # runner re-reads it.
        if args.config:
            from trajectory_features import V2Config

            cfg = V2Config.from_dict(
                json.loads(Path(args.config).read_text(encoding="utf-8")))
            logger.info("config ok: %s", cfg.to_dict())
        extra = []
        if args.sample:
            extra += ["--sample", args.sample]
        if args.config:
            extra += ["--config", args.config]
        if args.seed is not None:
            extra += ["--seed", str(args.seed)]
        if args.quick:
            extra += ["--quick"]
        extra += ["--log-level", args.log_level]
        return _run_script("run_v2_analysis.py", extra)
    if args.command == "cross-day":
        extra = ["--seed", str(args.seed), "--log-level", args.log_level]
        if args.sample_a:
            extra += ["--sample-a", args.sample_a]
        if args.sample_b:
            extra += ["--sample-b", args.sample_b]
        if args.quick:
            extra += ["--quick"]
        return _run_script("run_cross_day_analysis.py", extra)
    if args.command == "v12":
        extra = ["--seed", str(args.seed), "--window", str(args.window),
                 "--log-level", args.log_level]
        if args.quick:
            extra += ["--quick"]
        return _run_script("run_v12_analysis.py", extra)
    if args.command == "demo":
        from demo import (
            DEFAULT_SAMPLE,
            print_demo_summary,
            run_synthetic_demo,
            score_sample,
        )

        try:
            summary = (run_synthetic_demo(seed=args.seed)
                       if args.synthetic else
                       score_sample(args.sample or DEFAULT_SAMPLE,
                                    out_csv=args.out, seed=args.seed))
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            return 2
        print_demo_summary(summary)
        return 0
    if args.command == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"])
    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
