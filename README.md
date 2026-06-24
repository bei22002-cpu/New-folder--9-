# Cattle Market Forecast

A modular cattle-market forecasting system with a pure-Python default runtime for offline use in constrained environments, plus optional scientific extras for richer modeling.

## What this scaffold includes

- Local SQLite caching with seeded sample data for immediate use
- Feature engineering for seasonality, lags, rolling windows, spreads, basis, and macro/supply indicators
- Baseline forecasts: seasonal naive, moving average, and linear trend
- Walk-forward backtesting and evaluation metrics
- A generated HTML dashboard report

## Default regions

The project defaults to a practical set of USDA AMS cash-market regions:

- Oklahoma City
- Nebraska
- Texas Panhandle
- Southern Plains
- Midwest

If you want different regions, update [config.yaml](config.yaml).

## Notes on public data

- USDA NASS Quick Stats requires a free API key.
- CME historical data is often paywalled, so the project uses public delayed/historical substitutes such as Yahoo Finance tickers `LE=F` and `GF=F`.
- USDA AMS, ERS, drought, and EIA coverage can be intermittent or region-specific; ingestion code is written to fail gracefully and reuse cached data when a source is unavailable.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install -e .[dev]
```

If you want the heavier scientific stack later, install `pip install -e .[scientific,deep-learning,prophet,forecasting]` in a compatible Python 3.11+ environment.

## Run

Refresh data:

```bash
cattle-forecast refresh --config config.yaml
```

Seed sample data for offline development:

```bash
cattle-forecast bootstrap --config config.yaml
```

Backtest models:

```bash
cattle-forecast backtest --config config.yaml
```

Launch the dashboard:

```bash
cattle-forecast dashboard --config config.yaml
```

Helper scripts are also available under [scripts](scripts):

- `python scripts/bootstrap_sample_data.py`
- `python scripts/run_dashboard.py`

## Project layout

- [cattle_market_forecast/data_ingestion](cattle_market_forecast/data_ingestion) one module per data source
- [cattle_market_forecast/features](cattle_market_forecast/features) feature pipeline
- [cattle_market_forecast/models](cattle_market_forecast/models) baselines and deep learning models
- [cattle_market_forecast/evaluation](cattle_market_forecast/evaluation) backtesting and metrics
- [cattle_market_forecast/dashboard](cattle_market_forecast/dashboard) Streamlit app
- [notebooks](notebooks) exploratory work

## Next steps

1. Populate `NASS_API_KEY` in your environment.
2. Choose the final USDA AMS cash regions if you want different defaults.
3. Run the refresh command once the data sources are enabled in your environment.
