from __future__ import annotations

from cattle_market_forecast.config import load_config
from cattle_market_forecast.runtime import write_dashboard_report


def main() -> None:
    config = load_config("config.yaml")
    report_path = write_dashboard_report(config)
    print(f"Wrote dashboard report to {report_path}")


if __name__ == "__main__":
    main()
