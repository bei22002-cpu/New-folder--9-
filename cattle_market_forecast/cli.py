# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .runtime import (
    build_feature_rows,
    format_feature_preview,
    format_metrics_table,
    load_market_rows,
    run_backtest,
    seed_sample_cache,
    write_dashboard_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cattle-forecast")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_argument(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config", default="config.yaml", help="Path to config YAML")

    add_config_argument(subparsers.add_parser("refresh", help="Refresh cached source data"))
    add_config_argument(subparsers.add_parser("bootstrap", help="Seed the local cache with sample data"))
    add_config_argument(subparsers.add_parser("backtest", help="Run walk-forward backtests"))
    add_config_argument(subparsers.add_parser("features", help="Build engineered features"))
    add_config_argument(subparsers.add_parser("dashboard", help="Launch the dashboard report"))

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "refresh":
        cache_path = seed_sample_cache()
        print(f"Seeded sample cache at {cache_path}")
        return

    if args.command == "bootstrap":
        cache_path = seed_sample_cache()
        print(f"Seeded sample cache at {cache_path}")
        return

    if args.command == "features":
        rows = build_feature_rows(load_market_rows(config))
        print(format_feature_preview(rows))
        return

    if args.command == "dashboard":
        report_path = write_dashboard_report(config)
        print(f"Wrote dashboard report to {report_path}")
        return

    if args.command == "backtest":
        results = run_backtest(config)
        print(format_metrics_table(results))
        return
