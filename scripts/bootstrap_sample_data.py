from __future__ import annotations

from cattle_market_forecast.runtime import seed_sample_cache


def main() -> None:
    cache_path = seed_sample_cache()
    print(f"Seeded sample cache at {cache_path}")


if __name__ == "__main__":
    main()
