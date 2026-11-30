"""Shared code for the OOS risk app and the deployment pipeline.

Turns a carrier's earlier record (counts stored in assets/carriers_*.parquet) and the
inspection details into the exact features the LightGBM models were trained on, then
scores them. The formulas match carrier_history_final.ipynb.
"""
import glob
import gzip
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

# Readable groups for explaining a score (feature -> group name)
GROUPS = {
    "Carrier's overall OOS record": ["hist_has", "hist_log_n", "hist_oos_rate", "hist_veh_rate", "hist_drv_rate",
                                     "hist_hz_rate", "hist_lvl12_share"],
    "Carrier's recent record": ["hist_days_since", "hist_last_oos", "hist_log_n90", "hist_oos90_rate",
                                "hist_log_n365", "hist_oos365_rate", "hist_last3_oos"],
    "Carrier's past violations": ["hist_viol_avg", "hist_dviol_avg", "hist_vviol_avg"],
    "Carrier's record at this level": ["hist_lvl_oos_rate", "hist_lvl_log_n"],
    "County's OOS record": ["loc_oos_rate", "loc_oos365_rate", "loc_log_n"],
    "Inspection level": ["insp_level"],
    "State": ["report_state"],
    "Vehicle weight class": ["weight_class"],
    "Hazmat placard": ["hazmat_placard"],
    "Fixed site or roadside": ["facility"],
    "Time of day and weekday": ["start_hour", "insp_dow"],
    "Reason for the stop": ["size_weight_enf", "traffic_enf", "post_accident"],
    "Interstate carrier": ["interstate"],
    "Inspection year": ["insp_year"],
}
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}


def loc_key(state, county):
    """County key used in training: STATE-COUNTY_CODE ('?' when the county is unknown)."""
    c = "?" if county is None or (isinstance(county, float) and np.isnan(county)) or str(county).strip() == "" else str(county).strip()
    return f"{state}-{c}"


def norm_county(code):
    """'12', '12.0' and '012' all become '12' (used only to match user input to stored keys)."""
    s = str(code).strip()
    try:
        return str(int(float(s)))
    except ValueError:
        return s


# ----------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------
def build_features(req, carriers, counties, meta, need_level=True):
    """req: DataFrame with dot_number, insp_date, report_state, county_code, start_hour,
    weight_class, hazmat_placard, facility, interstate and (full model only) insp_level,
    size_weight_enf, traffic_enf, post_accident.
    carriers / counties: snapshot count tables. Returns a DataFrame of model inputs."""
    P, M, M_LOC = meta["priors"], meta["M"], meta["M_LOC"]
    snap = pd.Timestamp(meta["snapshot_date"])
    r = req.copy().reset_index(drop=True)
    r["insp_date"] = pd.to_datetime(r["insp_date"])
    r["dot_number"] = pd.to_numeric(r["dot_number"], errors="coerce").astype("Int64")
    c = r[["dot_number"]].merge(carriers, on="dot_number", how="left")

    def g(col):
        return c[col].astype(float).fillna(0).to_numpy() if col in c else np.zeros(len(c))

    def sm(num, den, p, m=M):
        return (g(num) + m * p) / (g(den) + m)

    n = g("n")
    out = pd.DataFrame(index=r.index)
    out["hist_has"] = (n > 0).astype(np.int8)
    out["hist_log_n"] = np.log1p(n)
    out["hist_oos_rate"] = sm("oos", "n", P["oos"])
    out["hist_veh_rate"] = sm("voos", "vn", P["veh"])
    out["hist_drv_rate"] = sm("doos", "dn", P["drv"])
    last = pd.to_datetime(c["last_date"]) if "last_date" in c else pd.Series(pd.NaT, index=c.index)
    days = (r["insp_date"] - last).dt.days
    out["hist_days_since"] = np.where(last.isna(), -1, np.maximum(days.fillna(-1), 1)).astype(float)
    out["hist_last_oos"] = g("last_oos").astype(np.int8)
    out["hist_log_n90"] = np.log1p(g("n90"))
    out["hist_oos90_rate"] = sm("oos90", "n90", P["oos"])
    out["hist_log_n365"] = np.log1p(g("n365"))
    out["hist_oos365_rate"] = sm("oos365", "n365", P["oos"])
    out["hist_last3_oos"] = g("last3_oos")
    out["hist_lvl12_share"] = sm("l12", "n", P["lvl12"])
    out["hist_hz_rate"] = sm("hoos", "hn", P["hz"])
    for k in meta["viol_keys"]:
        out[f"hist_{k}_avg"] = sm(k, f"{k}_n", P[k])

    if need_level:
        lvl = r["insp_level"].astype(str)
        ln = np.zeros(len(r)); lo = np.zeros(len(r)); pr = np.full(len(r), P["oos"])
        for L, rate in meta["level_rates"].items():
            mask = (lvl == L).to_numpy()
            if f"n_lvl_{L}" in c:
                ln[mask] = g(f"n_lvl_{L}")[mask]; lo[mask] = g(f"oos_lvl_{L}")[mask]
            pr[mask] = rate
        out["hist_lvl_oos_rate"] = (lo + M * pr) / (ln + M)
        out["hist_lvl_log_n"] = np.log1p(ln)

    # County: exact key first, then a normalized match, then the state's "unknown county" row
    keys = [loc_key(s, cc) for s, cc in zip(r["report_state"], r.get("county_code", pd.Series([None] * len(r))))]
    cidx = counties.set_index("loc")
    norm_map = meta.get("_county_norm")
    if norm_map is None:
        norm_map = {f"{k.split('-', 1)[0]}-{norm_county(k.split('-', 1)[1])}": k for k in cidx.index}
        meta["_county_norm"] = norm_map
    keys = [k if k in cidx.index else norm_map.get(f"{k.split('-', 1)[0]}-{norm_county(k.split('-', 1)[1])}", k) for k in keys]
    l = cidx.reindex(keys)
    p0 = P["oos"]
    ln_, lo_ = l["n"].fillna(0).to_numpy(float), l["oos"].fillna(0).to_numpy(float)
    out["loc_oos_rate"] = (lo_ + M_LOC * p0) / (ln_ + M_LOC)
    out["loc_oos365_rate"] = (l["oos365"].fillna(0).to_numpy(float) + M_LOC * p0) / (l["n365"].fillna(0).to_numpy(float) + M_LOC)
    out["loc_log_n"] = np.log1p(ln_)
    out["_county_found"] = l["n"].notna().to_numpy()
    out["_carrier_found"] = n > 0

    # Inspection details
    for col in ["report_state", "facility", "hazmat_placard", "weight_class"]:
        out[col] = r[col].astype(str)
    if need_level:
        out["insp_level"] = r["insp_level"].astype(str)
        for col in ["size_weight_enf", "traffic_enf", "post_accident"]:
            out[col] = pd.to_numeric(r[col], errors="coerce").fillna(0).astype(np.int8)
    out["start_hour"] = pd.to_numeric(r["start_hour"], errors="coerce").fillna(12).clip(0, 23).astype(np.int8)
    out["insp_dow"] = r["insp_date"].dt.isocalendar().day.astype(np.int8).to_numpy()   # Mon=1 ... Sun=7, as in training
    out["interstate"] = pd.to_numeric(r["interstate"], errors="coerce").fillna(1).astype(np.int8)
    out["insp_year"] = r["insp_date"].dt.year.astype(np.int16)
    return out


def to_model_frame(feat, model):
    X = feat[model["features"]].copy()
    for col, levels in model["categories"].items():
        if col in X:
            X[col] = pd.Categorical(X[col].astype(str), categories=levels)
    return X


# ----------------------------------------------------------------------------------------
# Models, scores, tiers
# ----------------------------------------------------------------------------------------
def _parts(path):
    if os.path.exists(path):
        return [path]
    parts = sorted(glob.glob(path + ".part*"))
    if not parts:
        raise FileNotFoundError(path)
    return parts


def read_parts(path):
    """Read a file, or its pieces path.part000, path.part001, ... if it was split for GitHub."""
    return b"".join(open(p, "rb").read() for p in _parts(path))


def total_mb(path):
    return sum(os.path.getsize(p) for p in _parts(path)) / 1e6


def split_file(path, max_mb=24):
    """Split a file into pieces under max_mb (GitHub web upload limit is 25 MB per file). Streams; low memory."""
    for old in glob.glob(path + ".part*"):
        os.remove(old)
    step = int(max_mb * 1e6)
    if os.path.getsize(path) <= step:
        return [path]
    out = []
    with open(path, "rb") as f:
        while True:
            chunk = f.read(step)
            if not chunk:
                break
            p = f"{path}.part{len(out):03d}"
            open(p, "wb").write(chunk); out.append(p)
    os.remove(path)
    return out


def load_model(path, cat_cols):
    """Load a gzipped LightGBM text model (whole or split) through temp files, so the text is never held in memory."""
    import shutil
    import tempfile
    tmpdir = tempfile.mkdtemp()
    gz, txt = os.path.join(tmpdir, "m.gz"), os.path.join(tmpdir, "m.txt")
    try:
        with open(gz, "wb") as fo:
            for p in _parts(path):
                with open(p, "rb") as fi:
                    shutil.copyfileobj(fi, fo, 16 << 20)
        with gzip.open(gz, "rb") as fi, open(txt, "wb") as fo:
            shutil.copyfileobj(fi, fo, 16 << 20)
        os.remove(gz)
        b = lgb.Booster(model_file=txt)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return {"booster": b, "features": b.feature_name(), "categories": dict(zip(cat_cols, b.pandas_categorical or []))}


def export_model(booster, path_gz, max_mb=24):
    """Save a booster as gzipped text (LightGBM writes the file itself; no copy in Python memory), split if large."""
    import shutil
    txt = path_gz[:-3]
    booster.save_model(txt)
    with open(txt, "rb") as fi, gzip.open(path_gz, "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo, 16 << 20)
    os.remove(txt)
    return split_file(path_gz, max_mb)


def score(feat, model):
    return model["booster"].predict(to_model_frame(feat, model))


def explain(feat, model, top=4):
    """Per-row contributions (log-odds) summed into readable groups."""
    X = to_model_frame(feat, model)
    contrib = model["booster"].predict(X, pred_contrib=True)[:, :-1]
    df = pd.DataFrame(contrib, columns=model["features"])
    grouped = df.T.groupby(lambda f: FEATURE_GROUP.get(f, f)).sum().T
    return grouped


def tier(scores, cut):
    """cut: score cut-offs for the riskiest 10%, 20% and 50% (set on the first deployment month)."""
    s = np.asarray(scores)
    return np.select([s >= cut["top10"], s >= cut["top20"], s >= cut["top50"]],
                     ["Very high (top 10%)", "High (top 10-20%)", "Medium (top 20-50%)"], "Low (bottom 50%)")


def percentile(scores, qgrid):
    """Share of calibration-month inspections with a lower score (0-100)."""
    return np.interp(np.asarray(scores), np.asarray(qgrid), np.linspace(0, 100, len(qgrid)))


# ----------------------------------------------------------------------------------------
# Asset loading (used by the app)
# ----------------------------------------------------------------------------------------
def load_assets(folder=ASSETS):
    meta = json.load(open(os.path.join(folder, "meta.json")))
    parts = sorted(glob.glob(os.path.join(folder, "carriers_*.parquet")))
    carriers = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    carriers["dot_number"] = carriers["dot_number"].astype("Int64")
    counties = pd.read_parquet(os.path.join(folder, "counties.parquet"))
    models = {k: load_model(os.path.join(folder, f"model_{k}.txt.gz"), meta["models"][k]["cat_cols"]) for k in ["full", "prestop"]}
    monitoring = pd.read_csv(os.path.join(folder, "monitoring.csv"))
    return meta, carriers, counties, models, monitoring
