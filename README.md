# Gold Stock Price Forecasting

Python implementation of gold-stock forecasting and downside-risk classification using VAR, CNN-iTransformer, LSTM, SVR and VCT hybrid models.

The pipeline uses 14 input series, eight target assets, 96-observation windows and a chronological 75:25 train/test split. Training uses the configurations in `config/parameters/`; VCT validation uses four forward folds.

## Setup

Use Python 3.12. Run all commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
# Train with saved configurations
python -m scripts.train_models --workers 2

# Validate the fixed VCT configuration
python -m scripts.validate_models

# Verify checkpoints and metrics
python -m scripts.verify_models

# Generate evaluation figures and tables
python -m scripts.build_publication_assets
```

For one asset, run `python -m scripts.train_models --asset 600547.SS`. Completed jobs are skipped. Use a clean `outputs/` directory to retrain from scratch. Validation and verification require the outputs of the preceding commands.

## Data Tools

```bash
# Audit data using cached supplier snapshots
python -m scripts.audit_data_sources

# Download supplemental market data
python -m scripts.download_market_data

# Generate exchange calendars in a separate directory
python -m scripts.build_trading_calendars --outdir outputs/calendar_preview
```

## Files

| Path | Purpose |
| --- | --- |
| `gold_forecasting/` | Data preparation, model definitions, training functions and metrics |
| `scripts/` | Training, validation, verification, plotting and data tools |
| `config/assets.json` | Target assets and protocol settings |
| `config/parameters/` | Saved model configurations |
| `data/raw/stock_prices.xlsx` | Primary price data |
| `data/supplemental/` | XAUUSD, DXY and USDCNY data |
| `data/calendars/` | Exchange schedules and checksum manifests |
| `data/source_verification/` | Cached quotes for data audits |

## Outputs

| Path | Contents |
| --- | --- |
| `outputs/forecasts/<ticker>/` | Predictions, metrics and checkpoints for each asset |
| `outputs/forecasts/all_assets_metrics.csv` | Combined forecasting metrics |
| `outputs/forecasts/verification.json` | Checkpoint verification results |
| `outputs/risk/` | Neural risk predictions and metrics |
| `outputs/logistic_risk/` | Logistic risk model and predictions |
| `outputs/publication/` | Evaluation figures and table data |
