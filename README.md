# OOS Risk Screener – deployment package (DSCI 5260, Group 1)

A web app that ranks roadside inspections by their chance of ending with an **out-of-service (OOS)** order. It uses the final LightGBM model with carrier and county history from the project. It is built with Streamlit, stored on GitHub and hosted free on Streamlit Community Cloud.

## What is in this folder

| File | Purpose |
|---|---|
| `deployment_pipeline.ipynb` | Runs on the laptop. Builds everything in `assets/` from `clean_data_final.parquet` and the final model, checks the app against the training features, and replays Apr–Aug 2026 month by month for monitoring |
| `app.py` | The Streamlit app (4 pages: check one vehicle, rank a list, model monitoring, about the model) |
| `oos_core.py` | Shared feature and scoring code, used by both the app and the pipeline, so they always match |
| `assets/` | Made by the pipeline: the two models, carrier and county records, cut-offs, monitoring table |
| `sample_list.csv` | Example input for the "Rank a list" page |
| `requirements.txt`, `packages.txt` | Packages Streamlit Cloud installs (`libgomp1` is needed by LightGBM on Linux) |
| `.streamlit/config.toml` | Black-and-white theme (optional) |
| `USER_GUIDE.md` | One-page guide for inspectors |

The large data file (`clean_data_final.parquet`, ~900 MB) **stays on the laptop**. The app only needs the small summaries in `assets/`.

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
1. Download the new month of FMCSA inspection data and add it to the raw file.
2. Run the cleaning notebook → `carrier_history_final.ipynb` → `deployment_pipeline.ipynb`.
3. Upload the new `assets/` files to GitHub (same names replace the old ones). Streamlit Cloud redeploys by itself.

Each run rebuilds carrier and county records up to the newest date and adds the new month to the monitoring page.

## Monitoring and retraining plan
* **Tracked every month:** OOS rate, ROC-AUC, PR-AUC, share flagged by the fixed top-20% cut-off, share of OOS caught, and score drift (PSI against the first month).
* **Alerts:** ROC-AUC more than 0.03 below the model's first month (0.78 for the full model); PSI above 0.2; OOS rate more than 3 points from the first month.
* **Retrain** (re-run `modeling_and_evaluation_final.ipynb` with the newest months as validation and test) when ROC-AUC stays more than 0.03 below its first month for two months in a row, PSI is above 0.2, or every six months at the latest.
* **Replace the model only if** the new one scores better on the newest held-out months.

## Assumptions and limits
* Carrier and county records stop at the latest data date; the last-90 and last-365-day counts are as of that date.
* Unknown USDOT numbers are scored like new carriers; unknown counties use the state's record.
* Scores rank inspections; they are not probabilities (class weights inflate them). The app shows tiers and percentiles.
* Tier cut-offs come from the first test month (Apr 2026). The OOS rate shown for each tier is what was observed that month.
* OOS is an inspection outcome, not crash risk, and reflects past enforcement choices. The app supports the inspector's decision; it does not make it.

## Troubleshooting
* **Build fails on Streamlit Cloud with a LightGBM error:** check `packages.txt` contains `libgomp1`.
* **"File too large" on GitHub:** set `MAX_MB = 20` in the pipeline and re-run the last cell.
* **App shows an error about `assets`:** the `assets` folder was not uploaded as a folder; upload it again keeping the folder name.
