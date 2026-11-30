"""OOS risk app – DSCI 5260 Group 1.
Ranks commercial vehicles by their chance of being placed out of service (OOS) at a roadside inspection.
Run locally:  streamlit run app.py
"""
import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import oos_core as core

st.set_page_config(page_title="OOS Risk Screener", page_icon="🚚", layout="wide")


@st.cache_resource(show_spinner="Loading model and carrier records…")
def assets():
    return core.load_assets()


meta, carriers, counties, models, monitoring = assets()
SNAP = pd.Timestamp(meta["snapshot_date"]).date()
LV = meta["levels"]
CAL = meta["calibration_month"]
NAMES = {"prestop": "Before-stop model", "full": "Full model"}
LEVEL_NAMES = {"I": "Level I – full inspection", "II": "Level II – walk-around", "III": "Level III – driver only",
               "V": "Level V – vehicle only (terminal)", "Other": "Other level"}
TIER_NOTE = {"Very high (top 10%)": "Inspect first", "High (top 10-20%)": "Strong candidate",
             "Medium (top 20-50%)": "Inspect if time allows", "Low (bottom 50%)": "Low priority"}
REQUIRED = ["dot_number", "insp_date", "report_state", "county_code", "start_hour", "weight_class", "hazmat_placard",
            "facility", "interstate"]
FULL_ONLY = ["insp_level", "size_weight_enf", "traffic_enf", "post_accident"]


def ordered(col):
    common = meta["common_values"].get(col, [])
    return [v for v in common if v in LV[col]] + [v for v in LV[col] if v not in common]


def score_frame(req, key):
    feat = core.build_features(req, carriers, counties, meta, need_level=(key == "full"))
    m = models[key]
    p = core.score(feat, m)
    return feat, p, core.tier(p, meta["cuts"][key]), core.percentile(p, meta["qgrid"][key])


def county_options(state):
    c = counties[(counties.state == state) & (counties.county != "?")].sort_values("n", ascending=False)
    return ["Unknown"] + c.county.tolist(), dict(zip(c.county, c.n))


# ------------------------------------------------------------------------------------------
st.sidebar.title("🚚 OOS Risk Screener")
page = st.sidebar.radio("Page", ["Check one vehicle", "Rank a list", "Model monitoring", "About the model"])
st.sidebar.caption(f"Carrier records up to **{meta['data_end']}**  \n"
                   f"{meta['carriers']:,} carriers · {meta['counties']:,} counties  \n"
                   f"Assets built {meta['built']}")
st.sidebar.caption("Decision support only. The inspector makes the final call.")

# ------------------------------------------------------------------------------------------
if page == "Check one vehicle":
    st.title("Check one vehicle")
    st.write("Enter what is known about the vehicle. The app looks up the carrier's earlier inspections and the "
             "county's record, then places the inspection in a risk tier.")
    started = st.toggle("The inspection has started (level and reason for the stop are known)", value=False,
                        help="Off: before-stop model, for choosing which vehicle to inspect. "
                             "On: full model, which also uses the inspection level and stop reason.")
    key = "full" if started else "prestop"
    if True:
        c1, c2, c3 = st.columns(3)
        dot = c1.text_input("USDOT number", value="", placeholder="e.g. 1234567")
        state = c2.selectbox("State", LV["report_state"],
                             index=LV["report_state"].index("TX") if "TX" in LV["report_state"] else 0)
        opts, ncount = county_options(state)
        county = c3.selectbox("County code", opts,
                              format_func=lambda c: c if c == "Unknown" else f"{c}  ({ncount.get(c, 0):,} past inspections)")
        c4, c5, c6 = st.columns(3)
        date = c4.date_input("Inspection date", value=SNAP, min_value=SNAP)
        hour = c5.slider("Hour of day", 0, 23, 10)
        weight = c6.selectbox("Weight class (lb)", ordered("weight_class"))
        c7, c8, c9 = st.columns(3)
        placard = c7.selectbox("Hazmat placard", ordered("hazmat_placard"),
                               format_func=lambda v: {"Y": "Yes", "N": "No", "None": "Not recorded"}.get(v, v))
        facility = c8.selectbox("Site", ordered("facility"))
        inter = c9.radio("Interstate carrier", ["Yes", "No"], horizontal=True)
        level, swe, tre, acc = "I", 0, 0, 0
        if started:
            c10, c11 = st.columns([1, 2])
            level = c10.selectbox("Inspection level", LV["insp_level"], format_func=lambda v: LEVEL_NAMES.get(v, v))
            reasons = c11.multiselect("Reason for the stop", ["Size and weight enforcement", "Traffic enforcement", "Post-crash"])
            swe, tre, acc = [int(r in reasons) for r in ["Size and weight enforcement", "Traffic enforcement", "Post-crash"]]
        go = st.button("Check risk", type="primary")

    if go:
        dot_num = pd.to_numeric(dot.strip() or np.nan, errors="coerce")
        req = pd.DataFrame([{"dot_number": dot_num, "insp_date": date, "report_state": state,
                             "county_code": None if county == "Unknown" else county, "start_hour": hour,
                             "weight_class": weight, "hazmat_placard": placard, "facility": facility,
                             "interstate": int(inter == "Yes"), "insp_level": level, "size_weight_enf": swe,
                             "traffic_enf": tre, "post_accident": acc}])
        feat, p, t, pct = score_frame(req, key)
        t, pct = t[0], float(pct[0])
        rate = meta["tier_oos_rates"][key].get(t)
        st.divider()
        a, b, c = st.columns([1.3, 1, 1])
        a.metric("Risk tier", t.split(" (")[0])
        a.caption(f"**{TIER_NOTE[t]}** · {t.split(' (')[1].rstrip(')')} of inspections")
        b.metric("Riskier than", f"{pct:.0f}%", help=f"Share of all inspections in {CAL} with a lower score")
        b.caption(f"of inspections in {CAL}")
        c.metric(f"OOS rate in this tier ({CAL})", f"{rate:.0%}" if rate is not None else "–",
                 help="Share of inspections in this tier that were actually placed out of service in the first deployment month")
        st.caption(f"{NAMES[key]}. The score ranks inspections; it is not a calibrated probability.")

        left, right = st.columns(2)
        with left:
            st.subheader("Carrier record")
            row = carriers[carriers.dot_number == dot_num] if pd.notna(dot_num) else carriers.iloc[0:0]
            if row.empty:
                st.info("No earlier inspections found for this USDOT number. The tier is based on the vehicle, "
                        "the location and the time only (treated like a carrier with no history).")
            else:
                r = row.iloc[0]
                st.write(pd.DataFrame({"": ["Earlier inspections", "Placed OOS", "Last 365 days", "Last inspection",
                                            "Last inspection result"],
                                       "Value": [f"{int(r.n):,}", f"{int(r.oos):,} ({r.oos / r.n:.0%})",
                                                 f"{int(r.n365):,} inspections, {int(r.oos365):,} OOS",
                                                 str(pd.Timestamp(r.last_date).date()),
                                                 "OOS" if r.last_oos == 1 else "Not OOS"]}).set_index(""))
            if not feat["_county_found"].iloc[0]:
                st.caption("County not found; the state-wide average is used.")
        with right:
            st.subheader("What drove this tier")
            ex = core.explain(feat, models[key]).iloc[0].sort_values()
            ex = ex[ex.abs() > 1e-3]
            show = pd.concat([ex.head(3), ex.tail(4)]).drop_duplicates()
            df = pd.DataFrame({"factor": show.index, "effect": show.values})
            df["direction"] = np.where(df.effect > 0, "raises risk", "lowers risk")
            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X("effect:Q", title="Effect on the score (log-odds)"),
                y=alt.Y("factor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                                               range=["#222222", "#AAAAAA"]), legend=alt.Legend(title=None)))
            st.altair_chart(chart, width="stretch")

# ------------------------------------------------------------------------------------------
elif page == "Rank a list":
    st.title("Rank a list of vehicles")
    st.write("Upload a CSV with one row per vehicle. The app scores every row and sorts the list from highest to "
             "lowest risk, so the top of the list can be inspected first.")
    with st.expander("Required columns"):
        st.markdown(
            "| column | example | notes |\n|---|---|---|\n"
            "| dot_number | 1234567 | USDOT number (blank if unknown) |\n"
            "| insp_date | 2026-09-01 | YYYY-MM-DD |\n"
            "| report_state | TX | two-letter state |\n"
            "| county_code | 201 | county code as in the FMCSA file (blank if unknown) |\n"
            "| start_hour | 14 | 0–23 |\n"
            f"| weight_class | 26k-80k | one of {', '.join(LV['weight_class'])} |\n"
            f"| hazmat_placard | N | one of {', '.join(LV['hazmat_placard'])} |\n"
            f"| facility | Roadside | one of {', '.join(LV['facility'])} |\n"
            "| interstate | 1 | 1 = interstate, 0 = intrastate |\n\n"
            f"Optional (uses the full model when all four are present): insp_level ({', '.join(LV['insp_level'])}), "
            "size_weight_enf, traffic_enf, post_accident (0/1).")
    sample = open(os.path.join(core.HERE, "sample_list.csv"), "rb").read()
    st.download_button("Download sample CSV", sample, "sample_list.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    use_sample = st.checkbox("Use the sample list instead", value=up is None)
    src = up if up is not None and not use_sample else (io.BytesIO(sample) if use_sample else None)
    if src is not None:
        df = pd.read_csv(src, dtype=str, keep_default_na=False)   # keeps the category "None" as text
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()
        key = "full" if all(c in df.columns for c in FULL_ONLY) else "prestop"
        d = pd.to_datetime(df.insp_date, errors="coerce")
        early = int((d < pd.Timestamp(SNAP)).sum())
        df["insp_date"] = d.where(d >= pd.Timestamp(SNAP), pd.Timestamp(SNAP)).dt.date
        bad = {c: sorted(set(df[c].astype(str)) - set(LV[c])) for c in ["report_state", "weight_class", "hazmat_placard", "facility"]}
        bad = {c: v for c, v in bad.items() if v}
        if bad:
            st.warning("Values not seen in training are treated as unknown: " + "; ".join(f"{c}: {v[:5]}" for c, v in bad.items()))
        if early:
            st.caption(f"{early} dates before {SNAP} were moved to {SNAP}, so only earlier records are used.")
        feat, p, t, pct = score_frame(df, key)
        out = df.copy()
        out.insert(0, "risk_tier", t); out.insert(1, "risk_percentile", np.round(pct, 1))
        out.insert(2, "carrier_found", feat["_carrier_found"].values)
        out = out.sort_values("risk_percentile", ascending=False).reset_index(drop=True)
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        st.success(f"Scored {len(out):,} rows with the {NAMES[key].lower()}.")
        counts = out.risk_tier.value_counts().reindex(list(TIER_NOTE)).fillna(0).astype(int)
        cols = st.columns(4)
        for col, (tname, n) in zip(cols, counts.items()):
            col.metric(tname.split(" (")[0], f"{n:,}")
            col.caption(TIER_NOTE[tname])
        st.dataframe(out, width="stretch", hide_index=True, height=420)
        st.download_button("Download ranked list", out.to_csv(index=False).encode(), "ranked_list.csv", "text/csv",
                           type="primary")

# ------------------------------------------------------------------------------------------
elif page == "Model monitoring":
    st.title("Model monitoring")
    st.write(f"The test period was replayed month by month as if the app had been live. Risk-tier cut-offs were fixed "
             f"on the first month ({CAL}) and kept. An alert is raised when ROC-AUC falls more than 0.03 below "
             f"the model's first month, when the score distribution shifts (PSI above 0.2), or when the OOS rate moves "
             f"more than 3 points from the first month.")
    key = st.radio("Model", ["prestop", "full"], format_func=NAMES.get, horizontal=True, index=1)
    mon = monitoring[monitoring.model == key].copy()
    ov = meta["test_overall"][key]
    a, b, c, d = st.columns(4)
    a.metric("Test inspections", f"{ov['inspections']:,}")
    b.metric("ROC-AUC (whole test period)", f"{ov['roc_auc']:.3f}")
    c.metric("PR-AUC (whole test period)", f"{ov['pr_auc']:.3f}")
    c.caption(f"Baseline (OOS rate): {ov['oos_rate']:.3f}")
    alerts = mon[mon.alert.fillna("") != ""]
    d.metric("Months with an alert", f"{len(alerts)} of {len(mon)}")

    long = mon.melt(id_vars="month", value_vars=["roc_auc", "pr_auc", "oos_caught", "oos_rate"],
                    var_name="kpi", value_name="value")
    long["kpi"] = long.kpi.map({"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "oos_caught": "OOS caught by top-20% flag",
                                "oos_rate": "Actual OOS rate"})
    line = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("kpi:N", legend=alt.Legend(title=None, orient="bottom", labelLimit=300),
                        scale=alt.Scale(range=["#111111", "#2F6FAB", "#8A8A8A", "#C17D11"])), tooltip=["month", "kpi", alt.Tooltip("value:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"y": [meta["alert_roc"][key]]})).mark_rule(color="#B00020", strokeDash=[2, 2]).encode(y="y:Q")
    st.altair_chart((line + rule).properties(height=340), width="stretch")
    st.caption(f"Red dashed line: ROC-AUC alert level for this model ({meta['alert_roc'][key]:.3f}).")

    psi = alt.Chart(mon).mark_bar(color="#555555").encode(x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)),
                                                          y=alt.Y("score_psi:Q", title="Score drift (PSI)"))
    st.altair_chart((psi + alt.Chart(pd.DataFrame({"y": [0.2]})).mark_rule(color="#B00020", strokeDash=[2, 2]).encode(y="y:Q"))
                    .properties(height=200), width="stretch")
    show = mon.drop(columns=["model", "alert_level"], errors="ignore").rename(columns={"inspections": "inspections", "oos_rate": "OOS rate", "roc_auc": "ROC-AUC",
                                                     "pr_auc": "PR-AUC", "share_flagged": "share flagged (top-20% cut-off)",
                                                     "oos_caught": "OOS caught", "oos_rate_flagged": "OOS rate among flagged",
                                                     "score_psi": "PSI", "alert": "alert"})
    st.dataframe(show, hide_index=True, width="stretch")
    st.subheader("Retraining plan")
    st.markdown(
        "* **Monthly:** add the new month of FMCSA inspections, rebuild carrier history and re-run the deployment "
        "pipeline. This refreshes the carrier and county records and adds the month to this page.\n"
        "* **Retrain** (re-run the modeling notebook with the newest months as validation and test) when any of these holds: "
        "ROC-AUC more than 0.03 below its first month for two months in a row, PSI above 0.2, or every six months at the latest.\n"
        "* **Before replacing the model:** the new model must beat the current one on the newest held-out months "
        "(PR-AUC and ROC-AUC); otherwise keep the current one.")

# ------------------------------------------------------------------------------------------
else:
    st.title("About the model")
    full, pre = meta["test_overall"]["full"], meta["test_overall"]["prestop"]
    st.markdown(f"""
**Purpose.** Rank roadside inspections by their chance of ending with an out-of-service (OOS) order, so inspectors can
focus on the riskiest vehicles. It supports, and does not replace, the inspector's judgment.

**Data.** FMCSA Motor Carrier Management Information System inspection records, October 2023 – August 2026
(about 8.3 million inspections). Training: Oct 2023 – Mar 2026. Test (never used for training): Apr – Aug 2026.

**Models.** LightGBM gradient boosting with balanced class weights.

| | Uses | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Before-stop model | vehicle, location, time and carrier/county history | {pre['roc_auc']:.3f} | {pre['pr_auc']:.3f} |
| Full model | the above + inspection level, same-level history and stop reason | {full['roc_auc']:.3f} | {full['pr_auc']:.3f} |

Test OOS rate: {full['oos_rate']:.1%}. A random ranking would give a PR-AUC equal to this rate.

**Carrier and county history.** Built only from inspections **before** the inspection day: the carrier's earlier OOS,
vehicle and driver OOS rates, violations per inspection, last 90 and 365 days, the last three inspection days, its record at
the same inspection level, and the county's OOS rate. Rates are smoothed toward the national average
({meta['M']} inspections for carriers, {meta['M_LOC']} for counties), so carriers with few inspections are not judged on one result.

**Risk tiers.** Cut-offs for the riskiest 10%, 20% and 50% come from the first deployment month ({CAL}).
The raw score is not a probability (class weights push scores up), so the app shows tiers and percentiles instead.

**Assumptions and limits.**
* Carrier records stop at {meta['data_end']}. For later dates the last-90 and last-365-day counts are as of that day.
* A carrier with no record (or a wrong USDOT number) is scored like a new carrier.
* County codes follow the FMCSA file; an unknown county uses the state's records.
* OOS is an inspection outcome, not a crash-risk measure. The model reflects past inspection practice, including where and
  whom officers chose to inspect.
* The score should never be the only reason to stop or not stop a vehicle.
""")
