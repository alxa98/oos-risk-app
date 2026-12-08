# OOS Risk Screener – deployment package (DSCI 5260, Group 1)

A web app that ranks roadside inspections by their chance of ending with an **out-of-service (OOS)** order. It uses the final LightGBM model with carrier and county history from the project. It is built with Streamlit, stored on GitHub and hosted free on Streamlit Community Cloud.

## What is in this folder

| File | Purpose |
|---|---|
| `refresh_pipeline.ipynb` | **Use this for new data.** One notebook from the new FMCSA CSV to new `assets/`: clean → split → carrier history → snapshot → checks → monitoring. `MODE = "refresh"` (monthly) or `"retrain"` |
| `deployment_pipeline.ipynb` | First build only (already done): made `assets/` from the project's `clean_data_final.parquet` and `final_lightgbm.joblib` |
| `app.py` | The Streamlit app (5 pages: check one vehicle, carrier dashboard, rank a list, model monitoring, about the model) |
| `carrier_dashboard.py` | The Carrier dashboard page: search a carrier by USDOT or name, its history, national comparison, leaderboards |
| `dashboard_assets.py` | Builds the dashboard files in `assets/` (used by `build_dashboard_assets.ipynb` and `refresh_pipeline.ipynb`) |
| `build_dashboard_assets.ipynb` | One-time build of the dashboard files from the latest run (about 5 minutes) |
| `oos_core.py` | Shared feature and scoring code, used by both the app and the pipeline, so they always match |
| `assets/` | Made by the pipeline: the two models, carrier and county records, cut-offs, monitoring table |
| `sample_list.csv` | Example input for the "Rank a list" page |
| `requirements.txt`, `packages.txt` | Packages Streamlit Cloud installs (`libgomp1` is needed by LightGBM on Linux) |
| `.streamlit/config.toml` | Black-and-white theme (optional) |
| `USER_GUIDE.md` | One-page guide for inspectors |

The large data file (`clean_data_final.parquet`, ~900 MB) **stays on the laptop**. The app only needs the small summaries in `assets/`.

## Carrier dashboard
Search a carrier by **USDOT number or name** (or click a carrier in the leaderboards) to see:
its current risk tier, inspections and OOS rates vs the national average, a monthly (or quarterly) trend, OOS rate by inspection level,
a map of where it was inspected, how it compares with carriers of similar size, OOS by type, and a downloadable inspection log.
Filters: date range, state and inspection level. Without a search the page shows the national trend, an OOS-rate map by state and two leaderboards.
The inspection records are stored compactly in `assets/insp_*.parquet` (sorted by USDOT) and read with DuckDB one carrier at a time.

## Two models

| Model | When | Uses |
|---|---|---|
| Before-stop | Choosing which vehicle to inspect | vehicle, location, time, carrier and county history |
| Full (final model) | After the inspection level and stop reason are known | everything above + inspection level, same-level history, stop reason |

## Step 1 – Build the assets (laptop, about 10–20 min)
1. Put this `oos_deployment` folder inside the project folder (next to `modeling_outputs`).
2. Open `deployment_pipeline.ipynb` from **inside** `oos_deployment` and check the three paths in the first cell:
   `DATA_PQ` (clean_data_final.parquet), `RAW_PQ` (inspections.parquet) and `FINAL_MODEL` (final_lightgbm.joblib). If the final model file is missing, the notebook retrains it.
3. Run all cells. Step 4 must print **PASS**. The last cell lists file sizes (each must be under 25 MB; large files are split automatically).

## Step 2 – Put it on GitHub
1. github.com → **New repository** → name `oos-risk-app` → Public → Create.
2. Click **uploading an existing file** → drag in everything inside `oos_deployment` (after Step 1, so `assets/` and `sample_list.csv` exist) → **Commit changes**.
   Drag the `assets` folder as a folder so the files keep the `assets/` path.

## Step 3 – Deploy on Streamlit Community Cloud
1. share.streamlit.io → sign in with GitHub → **Create app** → **Deploy a public app from GitHub**.
2. Repository `your-username/oos-risk-app`, branch `main`, main file `app.py` → **Deploy**.
3. The first build takes a few minutes. The app gets a link like `https://oos-risk-app.streamlit.app` to share.

To run it locally instead: `pip install streamlit` then `streamlit run app.py` in this folder.

## Monthly refresh (automated data workflow)
1. Download the newest FMCSA vehicle inspection CSV (the full file, all months) into `C:/fmcsa_work/`.
2. Open `refresh_pipeline.ipynb` from inside `oos_deployment`, set `CSV` to the new file, keep `MODE = "refresh"`, and Run All (about 15 minutes).
   * It writes everything into a new folder `C:/fmcsa_work/run_<date>/`; earlier files are never overwritten.
   * Step 4 compares with the previous `clean_data_final.parquet`; step 6 must print **PASS**; step 7 lists any alerts.
   * Old `assets/` are copied to `assets_backup_<date>/` before the new ones are written.
3. Upload the new `assets/` files and `sample_list.csv` to GitHub (same names replace the old ones). Streamlit Cloud redeploys by itself.

This one notebook replaces the earlier chain *DQ cell 2 → data_preparation → model_ready_dataset → rename → carrier_history_final → deployment_pipeline*, using the same rules (tested to give identical results). The rare-state list is frozen (AS, MP, VI → OTHER) and the split dates stay fixed, so the model always sees the same categories. Newer months are labelled `excluded`: they feed carrier history and appear as new months on the monitoring page.

## Monitoring and retraining plan
* **Tracked every month:** OOS rate, ROC-AUC, PR-AUC, share flagged by the fixed top-20% cut-off, share of OOS caught, and score drift (PSI against the first month).
* **Alerts:** ROC-AUC more than 0.03 below the model's first month (0.78 for the full model); PSI above 0.2; OOS rate more than 3 points from the first month.
* **Retrain** when ROC-AUC stays more than 0.03 below its first month for two months in a row, PSI is above 0.2, or every six months at the latest: in `refresh_pipeline.ipynb` set `MODE = "retrain"`, move `PERIODS` forward (e.g. train Oct 2023–Jun 2026, validation Jul–Aug 2026, test Sep–Nov 2026) and Run All (about 45 minutes). It trains both models with the final settings (no re-tuning or model comparison).
* **Replace the model only if** the new one scores higher on the new test period; otherwise the notebook stops and changes nothing.

## Assumptions and limits
* Carrier and county records stop at the latest data date; the last-90 and last-365-day counts are as of that date.
* Unknown USDOT numbers are scored like new carriers; unknown counties use the state's record.
* Scores rank inspections; they are not probabilities (class weights inflate them). The app shows tiers and percentiles.
* Tier cut-offs come from the first test month (Apr 2026, or the first month of the new test period after a retrain). The OOS rate shown for each tier is what was observed that month.
* OOS is an inspection outcome, not crash risk, and reflects past enforcement choices. The app supports the inspector's decision; it does not make it.

## Troubleshooting
* **Build fails on Streamlit Cloud with a LightGBM error:** check `packages.txt` contains `libgomp1`.
* **"File too large" on GitHub:** set `MAX_MB = 20` in the pipeline and re-run the last cell.
* **App shows an error about `assets`:** the `assets` folder was not uploaded as a folder; upload it again keeping the folder name.
