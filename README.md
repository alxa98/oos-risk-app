# OOS Risk Screener

**Live app:** [OOS Screener](https://oos-risk-app-wgxjx7cufm6v7tucxjhngv.streamlit.app/)

A web application that ranks roadside commercial vehicle inspections by their chance of ending with an out-of-service (OOS) order. It was built for the DSCI 5260 Business Analytics Capstone (University of North Texas, Group 1: Aarya Acharya, Anisha Nagothi, Aryan Hemanth, Garima Patel and Sagar Giri).

The app uses the project's final LightGBM model together with carrier and county inspection history built from the FMCSA Vehicle Inspection File (September 2023 onward). It is built with Streamlit and hosted on Streamlit Community Cloud.

> The app is hosted on the free tier, so it may take a minute to start if it has not been used recently.

## App pages

| Page | What it does |
|---|---|
| Check one vehicle | Enter a USDOT number and the vehicle and stop details to get a risk tier, a percentile and the main reasons for the score |
| Carrier dashboard | Search a carrier by USDOT number or name to see its risk tier, OOS rates compared with the national average, monthly trend, results by inspection level, a map of inspections, a comparison with similar-sized carriers and a downloadable inspection log |
| Rank a list | Upload a CSV of vehicles (see `sample_list.csv`) and download it sorted by risk |
| Model monitoring | Monthly ROC-AUC, PR-AUC, OOS rate, share of OOS caught and score drift |
| About the model | Data, features, assumptions and limits |

See `USER_GUIDE.md` for a one-page guide for inspectors.

## Two models

| Model | When to use | Inputs |
|---|---|---|
| Before-stop | Choosing which vehicle to inspect | Vehicle, location, time, carrier and county history |
| Full (final model) | After the inspection level and stop reason are known | Everything above plus inspection level, same-level history and stop reason |

Risk tiers (Very high, High, Medium, Low) use cut-offs set on April 2026, the first test month. The OOS rate shown for each tier is the rate observed in that month.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `carrier_dashboard.py` | The Carrier dashboard page |
| `oos_core.py` | Shared feature and scoring code, used by both the app and the refresh pipeline so they always match |
| `dashboard_assets.py` | Builds the dashboard files in `assets/` |
| `assets/` | The two models, carrier and county records, tier cut-offs, monitoring table and dashboard files (large files are split into parts under 25 MB) |
| `refresh_pipeline.ipynb` | Monthly refresh or retraining from a new FMCSA CSV |
| `deployment_pipeline.ipynb` | First build of `assets/` from the project's cleaned data and final model |
| `build_dashboard_assets.ipynb` | One-time build of the dashboard files |
| `sample_list.csv` | Example input for the Rank a list page |
| `requirements.txt`, `packages.txt` | Python packages and the system library (`libgomp1`) needed by LightGBM on Linux |
| `.streamlit/config.toml` | App theme |
| `USER_GUIDE.md` | Guide for inspectors |

The full cleaned dataset (about 900 MB) is not stored here. The app only needs the summaries in `assets/`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data refresh and retraining

The data is refreshed monthly with `refresh_pipeline.ipynb`:

1. Download the newest FMCSA Vehicle Inspection File (full CSV).
2. Set `CSV` to the new file, keep `MODE = "refresh"` and run all cells (about 15 minutes). The notebook cleans the data with the same rules as the project, rebuilds carrier and county history, runs a consistency check (the app's feature code must reproduce the training features) and updates the monitoring table. Old assets are backed up before new ones are written.
3. Upload the new `assets/` files. Streamlit Cloud redeploys automatically.

**Monitoring alerts:** ROC-AUC more than 0.03 below the first test month, population stability index (PSI) above 0.2, or OOS rate more than 3 points from the first test month.

**Retraining:** when ROC-AUC stays more than 0.03 below the first test month for two months in a row, PSI is above 0.2, or every six months at the latest. Set `MODE = "retrain"` and move the train, validation and test periods forward. The new model replaces the current one only if it scores higher on the new test period.

## Assumptions and limits

- Carrier and county records stop at the latest data date.
- Unknown USDOT numbers are scored as new carriers; unknown counties use the state's record.
- Scores rank inspections; they are not probabilities (class weights raise them). The app shows tiers and percentiles instead.
- OOS is an inspection outcome, not crash risk, and reflects past enforcement choices.
- The app supports the inspector's decision; it does not make it. It is a class project prototype, not an official FMCSA tool.

## Data source

Federal Motor Carrier Safety Administration. *Vehicle Inspection File* [Data set]. U.S. Department of Transportation. https://data.transportation.gov/Trucking-and-Motorcoaches/Vehicle-Inspection-File/fx4q-ay7w
