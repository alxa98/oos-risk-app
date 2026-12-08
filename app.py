"""OOS Risk Screener – DSCI 5260 Group 1.
Ranks commercial vehicles by their chance of being placed out of service (OOS) at a roadside inspection.
Run locally:  streamlit run app.py
"""
import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import carrier_dashboard
import oos_core as core

st.set_page_config(page_title="OOS Risk Screener", page_icon="🚚", layout="wide")


@st.cache_resource(show_spinner="Loading model and carrier records…")
def assets():
    return core.load_assets()


meta, carriers, counties, models, monitoring = assets()
SNAP = pd.Timestamp(meta["snapshot_date"]).date()
LV = meta["levels"]
CAL = meta["calibration_month"]
PER = meta.get("periods", {"train": ["2023-10-01", "2025-12-31"], "validation": ["2026-01-01", "2026-03-31"],
                           "test": ["2026-04-01", "2026-08-31"]})


def mon_label(d):
    return pd.Timestamp(d).strftime("%b %Y")


CAL_TXT = mon_label(CAL + "-01")
TRAIN_TXT = f"{mon_label(PER['train'][0])} – {mon_label(PER['validation'][1])}"
TEST_TXT = f"{mon_label(PER['test'][0])} – {mon_label(PER['test'][1])}"
NAMES = {"prestop": "Before-stop model", "full": "Full model"}
LEVEL_NAMES = {"I": "Level I – full inspection", "II": "Level II – walk-around", "III": "Level III – driver only",
               "V": "Level V – vehicle only (terminal)", "Other": "Other level"}
TIERS = {  # tier label -> (short name, advice, text color, background)
    "Very high (top 10%)": ("Very high", "Inspect first", "#B91C1C", "#FEE2E2"),
    "High (top 10-20%)": ("High", "Strong candidate", "#C2410C", "#FFEDD5"),
    "Medium (top 20-50%)": ("Medium", "Inspect if time allows", "#A16207", "#FEF9C3"),
    "Low (bottom 50%)": ("Low", "Low priority", "#15803D", "#DCFCE7"),
}
TIER_RANGE = {"Very high (top 10%)": "riskiest 10%", "High (top 10-20%)": "next 10%",
              "Medium (top 20-50%)": "next 30%", "Low (bottom 50%)": "lower half"}
REQUIRED = ["dot_number", "insp_date", "report_state", "county_code", "start_hour", "weight_class", "hazmat_placard",
            "facility", "interstate"]
FULL_ONLY = ["insp_level", "size_weight_enf", "traffic_enf", "post_accident"]
ACCENT, INK, MUTED = "#C2410C", "#1F2328", "#6B7280"

st.markdown(f"""
<style>
  .block-container {{padding-top: 3.6rem; max-width: 1280px;}}
  h1, h2, h3 {{letter-spacing: -0.01em;}}
  .kicker {{color: {ACCENT}; font-weight: 700; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; margin-bottom: .1rem;}}
  .page-title {{font-size: 2.1rem; font-weight: 800; color: {INK}; margin: 0 0 .25rem 0; line-height: 1.15;}}
  .page-sub {{color: {MUTED}; font-size: 1rem; margin-bottom: 1.2rem; max-width: 900px;}}
  .tile {{background: #F6F7F8; border-radius: 12px; padding: 14px 16px; height: 100%;}}
  .tile .lbl {{color: {MUTED}; font-size: .82rem; font-weight: 600;}}
  .tile .val {{color: {INK}; font-size: 1.75rem; font-weight: 800; line-height: 1.2; margin-top: 2px;}}
  .tile .sub {{color: {MUTED}; font-size: .8rem; margin-top: 2px;}}
  .tier-card {{border-radius: 16px; padding: 20px 22px; margin-bottom: 14px;}}
  .tier-card .lbl {{font-size: .8rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; opacity: .85;}}
  .tier-card .name {{font-size: 2.6rem; font-weight: 800; line-height: 1.1; margin: 4px 0 2px;}}
  .tier-card .advice {{font-size: 1.05rem; font-weight: 600;}}
  .meter {{position: relative; height: 12px; border-radius: 6px; margin: 16px 0 6px;
          background: linear-gradient(90deg, #DCFCE7 0%, #DCFCE7 50%, #FEF9C3 50%, #FEF9C3 80%, #FFEDD5 80%, #FFEDD5 90%, #FEE2E2 90%);}}
  .meter .pin {{position: absolute; top: -5px; width: 4px; height: 22px; border-radius: 2px; background: {INK};}}
  .meter-lbl {{display: flex; justify-content: space-between; color: {MUTED}; font-size: .75rem;}}
  .chip {{display: inline-block; border-radius: 999px; padding: 3px 10px; font-size: .78rem; font-weight: 700; margin: 0 6px 6px 0;}}
  .empty {{border: 1.5px dashed #D1D5DB; border-radius: 16px; padding: 28px; color: {MUTED};}}
  .status {{border-radius: 12px; padding: 12px 16px; font-weight: 600; margin: 4px 0 14px;}}
  section[data-testid="stSidebar"] .brand {{font-size: 1.35rem; font-weight: 800; color: {INK}; margin-bottom: 0;}}
  section[data-testid="stSidebar"] .brand-sub {{color: {MUTED}; font-size: .85rem; margin-bottom: .6rem;}}
</style>
""", unsafe_allow_html=True)


def header(kicker, title, sub):
    st.markdown(f'<div class="kicker">{kicker}</div><div class="page-title">{title}</div>'
                f'<div class="page-sub">{sub}</div>', unsafe_allow_html=True)


def tile(col, label, value, sub=""):
    col.markdown(f'<div class="tile"><div class="lbl">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def chip(tier_label, text=None):
    name, _, fg, bg = TIERS[tier_label]
    return f'<span class="chip" style="color:{fg};background:{bg}">{text or name}</span>'


def ordered(col):
    common = meta["common_values"].get(col, [])
    return [v for v in common if v in LV[col]] + [v for v in LV[col] if v not in common]


def score_frame(req, key):
    feat = core.build_features(req, carriers, counties, meta, need_level=(key == "full"))
    p = core.score(feat, models[key])
    return feat, p, core.tier(p, meta["cuts"][key]), core.percentile(p, meta["qgrid"][key])


def county_options(state):
    c = counties[(counties.state == state) & (counties.county != "?")].sort_values("n", ascending=False)
    return ["Unknown"] + c.county.tolist(), dict(zip(c.county, c.n))


# ------------------------------------------------------------------------------------------ sidebar
st.sidebar.markdown('<div class="brand">🚚 OOS Risk Screener</div>'
                    '<div class="brand-sub">Roadside inspection risk ranking</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Page", ["Check one vehicle", "Carrier dashboard", "Rank a list", "Model monitoring", "About the model"],
                        label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown(f"**Data up to {pd.Timestamp(meta['data_end']).strftime('%b %d, %Y')}**  \n"
                    f"{meta['carriers']:,} carriers · {meta['counties']:,} counties  \n"
                    f"Full model test ROC-AUC **{meta['test_overall']['full']['roc_auc']:.3f}**")
st.sidebar.caption(f"Updated {meta['built']}. Decision support only: the inspector makes the final call.")

# ------------------------------------------------------------------------------------------ check one vehicle
if page == "Check one vehicle":
    header("Screen a vehicle", "Check one vehicle",
           "Enter what you know about the truck. The app looks up the carrier's earlier inspections and the county's "
           "record, then places this inspection in a risk tier.")
    form, result = st.columns([5, 7], gap="large")
    with form:
        with st.container(border=True):
            mode = st.radio("When", ["Before the stop", "Inspection has started"], horizontal=True,
                            help="Before the stop: choose which truck to inspect (before-stop model). "
                                 "Inspection has started: level and stop reason are known (full model).")
            key = "full" if mode == "Inspection has started" else "prestop"
            st.markdown("**Carrier and place**")
            dot = st.text_input("USDOT number", value="", placeholder="e.g. 1234567")
            a, b = st.columns(2)
            state = a.selectbox("State", LV["report_state"],
                                index=LV["report_state"].index("TX") if "TX" in LV["report_state"] else 0)
            opts, ncount = county_options(state)
            county = b.selectbox("County code", opts,
                                 format_func=lambda c: c if c == "Unknown" else f"{c} ({ncount.get(c, 0):,} insp.)")
            st.markdown("**Truck and time**")
            a, b = st.columns(2)
            date = a.date_input("Inspection date", value=SNAP, min_value=SNAP)
            hour = b.slider("Hour of day", 0, 23, 10)
            a, b = st.columns(2)
            weight = a.selectbox("Weight class (lb)", ordered("weight_class"))
            placard = b.selectbox("Hazmat placard", ordered("hazmat_placard"),
                                  format_func=lambda v: {"Y": "Yes", "N": "No", "None": "Not recorded"}.get(v, v))
            a, b = st.columns(2)
            facility = a.selectbox("Site", ordered("facility"))
            inter = b.radio("Interstate carrier", ["Yes", "No"], horizontal=True)
            level, swe, tre, acc = "I", 0, 0, 0
            if key == "full":
                st.markdown("**Inspection**")
                level = st.selectbox("Inspection level", LV["insp_level"], format_func=lambda v: LEVEL_NAMES.get(v, v))
                reasons = st.multiselect("Reason for the stop", ["Size and weight enforcement", "Traffic enforcement", "Post-crash"])
                swe, tre, acc = [int(r in reasons) for r in ["Size and weight enforcement", "Traffic enforcement", "Post-crash"]]
            go = st.button("Check risk", type="primary", width="stretch")

    if go:
        st.session_state["req"] = {"dot_number": pd.to_numeric(dot.strip() or np.nan, errors="coerce"), "insp_date": date,
                                   "report_state": state, "county_code": None if county == "Unknown" else county,
                                   "start_hour": hour, "weight_class": weight, "hazmat_placard": placard,
                                   "facility": facility, "interstate": int(inter == "Yes"), "insp_level": level,
                                   "size_weight_enf": swe, "traffic_enf": tre, "post_accident": acc, "_key": key}

    with result:
        req = st.session_state.get("req")
        if req is None:
            st.markdown('<div class="empty"><b style="color:#1F2328;font-size:1.05rem">No vehicle checked yet</b><br>'
                        'Fill in the form and click <b>Check risk</b>. The result shows one of four tiers:<br><br>'
                        + "".join(chip(t, f"{v[0]} · {v[1]}") for t, v in TIERS.items()) + "</div>",
                        unsafe_allow_html=True)
        else:
            key_r = req["_key"]
            feat, p, t, pct = score_frame(pd.DataFrame([{k: v for k, v in req.items() if k != "_key"}]), key_r)
            t, pct = t[0], float(pct[0])
            name, advice, fg, bg = TIERS[t]
            rate = meta["tier_oos_rates"][key_r].get(t)
            st.markdown(f"""
            <div class="tier-card" style="background:{bg};color:{fg}">
              <div class="lbl">Risk tier · {NAMES[key_r]}</div>
              <div class="name">{name}</div>
              <div class="advice">{advice} — {TIER_RANGE[t]} of inspections</div>
              <div class="meter"><div class="pin" style="left:calc({pct:.1f}% - 2px)"></div></div>
              <div class="meter-lbl" style="color:{fg}"><span>Lower risk</span><span>Riskier than {pct:.0f}% of inspections</span><span>Higher risk</span></div>
            </div>""", unsafe_allow_html=True)
            dot_num = req["dot_number"]
            row = carriers[carriers.dot_number == dot_num] if pd.notna(dot_num) else carriers.iloc[0:0]
            a, b, c = st.columns(3)
            tile(a, "Riskier than", f"{pct:.0f}%", f"of inspections in {CAL_TXT}")
            tile(b, "OOS rate in this tier", f"{rate:.0%}" if rate is not None else "–", f"actual, {CAL_TXT}")
            if row.empty:
                tile(c, "Carrier's past OOS rate", "No record", "scored like a new carrier")
            else:
                r = row.iloc[0]
                tile(c, "Carrier's past OOS rate", f"{r.oos / r.n:.0%}", f"{int(r.oos):,} of {int(r.n):,} inspections")
            st.write("")
            why, rec = st.tabs(["What drove this tier", "Carrier record"])
            with why:
                ex = core.explain(feat, models[key_r]).iloc[0].sort_values()
                ex = ex[ex.abs() > 1e-3]
                show = pd.concat([ex.head(3), ex.tail(4)]).drop_duplicates()
                df = pd.DataFrame({"factor": show.index, "effect": show.values})
                df["direction"] = np.where(df.effect > 0, "Raises risk", "Lowers risk")
                chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18).encode(
                    x=alt.X("effect:Q", title="Effect on the score"),
                    y=alt.Y("factor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                                   range=[ACCENT, "#9CA3AF"]),
                                    legend=alt.Legend(title=None, orient="bottom")),
                    tooltip=["factor", alt.Tooltip("effect:Q", format=".2f")]).properties(height=260)
                st.altair_chart(chart, width="stretch")
            with rec:
                if row.empty:
                    st.info("No earlier inspections found for this USDOT number. The tier uses the truck, place and "
                            "time only, like a carrier with no history.")
                else:
                    r = row.iloc[0]
                    st.dataframe(pd.DataFrame({
                        "Item": ["Earlier inspections", "Placed OOS", "Last 365 days", "Last 90 days", "Last inspection",
                                 "Last inspection result"],
                        "Value": [f"{int(r.n):,}", f"{int(r.oos):,} ({r.oos / r.n:.0%})",
                                  f"{int(r.n365):,} inspections, {int(r.oos365):,} OOS",
                                  f"{int(r.n90):,} inspections, {int(r.oos90):,} OOS",
                                  pd.Timestamp(r.last_date).strftime("%b %d, %Y"),
                                  "OOS" if r.last_oos == 1 else "Not OOS"]}), hide_index=True, width="stretch")
                if not feat["_county_found"].iloc[0]:
                    st.caption("County not found; the state's records are used.")
            st.caption("Tiers rank inspections against each other; the score is not a probability.")

# ------------------------------------------------------------------------------------------ carrier dashboard
elif page == "Carrier dashboard":
    carrier_dashboard.render(globals())

# ------------------------------------------------------------------------------------------ rank a list
elif page == "Rank a list":
    header("Plan a shift", "Rank a list of vehicles",
           "Upload a CSV with one row per vehicle. Every row is scored and the list is sorted from highest to lowest "
           "risk, so the top of the list can be inspected first.")
    sample = open(os.path.join(core.HERE, "sample_list.csv"), "rb").read()
    a, b = st.columns([3, 2], gap="large")
    with a:
        up = st.file_uploader("Upload CSV", type="csv")
        use_sample = st.checkbox("Use the sample list (200 real trucks from the test period)", value=up is None)
    with b:
        with st.expander("Required columns", expanded=False):
            st.markdown(
                "| column | example |\n|---|---|\n| dot_number | 1234567 (blank if unknown) |\n"
                "| insp_date | 2026-12-01 |\n| report_state | TX |\n| county_code | 201 (blank if unknown) |\n"
                "| start_hour | 14 |\n"
                f"| weight_class | {', '.join(LV['weight_class'])} |\n| hazmat_placard | {', '.join(LV['hazmat_placard'])} |\n"
                f"| facility | {', '.join(LV['facility'])} |\n| interstate | 1 or 0 |\n\n"
                f"Add insp_level ({', '.join(LV['insp_level'])}), size_weight_enf, traffic_enf and post_accident (0/1) "
                "to use the full model.")
        st.download_button("Download sample CSV", sample, "sample_list.csv", "text/csv", width="stretch")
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
        out.insert(0, "risk_tier", [TIERS[x][0] for x in t])
        out.insert(1, "risk_percentile", np.round(pct, 1))
        out.insert(2, "carrier_found", feat["_carrier_found"].values)
        out = out.sort_values("risk_percentile", ascending=False).reset_index(drop=True)
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        st.divider()
        counts = pd.Series(t).value_counts().reindex(list(TIERS)).fillna(0).astype(int)
        cols = st.columns(4)
        for col, (tname, n) in zip(cols, counts.items()):
            name, advice, fg, bg = TIERS[tname]
            col.markdown(f'<div class="tile" style="background:{bg}"><div class="lbl" style="color:{fg}">{name}</div>'
                         f'<div class="val" style="color:{fg}">{n:,}</div><div class="sub" style="color:{fg}">{advice}</div></div>',
                         unsafe_allow_html=True)
        st.write("")
        f1, f2 = st.columns([3, 1])
        keep = f1.multiselect("Show tiers", [v[0] for v in TIERS.values()], default=[v[0] for v in TIERS.values()])
        f2.download_button("Download ranked list", out.to_csv(index=False).encode(), "ranked_list.csv", "text/csv",
                           type="primary", width="stretch")
        st.dataframe(out[out.risk_tier.isin(keep)], width="stretch", hide_index=True, height=440,
                     column_config={
                         "rank": st.column_config.NumberColumn("Rank", width="small"),
                         "risk_tier": st.column_config.TextColumn("Risk tier"),
                         "risk_percentile": st.column_config.ProgressColumn("Riskier than (%)", min_value=0, max_value=100, format="%.0f"),
                         "carrier_found": st.column_config.CheckboxColumn("Carrier on record"),
                     })
        st.caption(f"Scored {len(out):,} rows with the {NAMES[key].lower()}.")

# ------------------------------------------------------------------------------------------ monitoring
elif page == "Model monitoring":
    header("Is the model still working?", "Model monitoring",
           f"Every month after training ({TEST_TXT} and later) is scored as if the app had been live and compared with "
           f"what actually happened. Tier cut-offs were fixed on {CAL_TXT}.")
    key = st.radio("Model", ["full", "prestop"], format_func=NAMES.get, horizontal=True)
    mon = monitoring[monitoring.model == key].copy()
    mon["alert"] = mon["alert"].fillna("") if "alert" in mon else ""
    ov = meta["test_overall"][key]
    alerts = mon[mon.alert != ""]
    if len(alerts):
        st.markdown(f'<div class="status" style="background:#FEE2E2;color:#B91C1C">⚠ {len(alerts)} month(s) with an alert: '
                    + "; ".join(f"{m}: {a}" for m, a in zip(alerts.month, alerts.alert)) + "</div>", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="status" style="background:#DCFCE7;color:#15803D">✓ All {len(mon)} months healthy: '
                    f'no drop in accuracy, no drift</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    tile(a, "Test inspections", f"{ov['inspections']:,}", TEST_TXT)
    tile(b, "ROC-AUC", f"{ov['roc_auc']:.3f}", f"alert below {meta['alert_roc'][key]:.3f}")
    tile(c, "PR-AUC", f"{ov['pr_auc']:.3f}", f"random guess = {ov['oos_rate']:.3f}")
    caught = float((mon.oos_caught * mon.inspections * mon.oos_rate).sum() / (mon.inspections * mon.oos_rate).sum())
    tile(d, "OOS caught in top 20%", f"{caught:.0%}", "random = 20%")
    st.write("")

    long = mon.melt(id_vars="month", value_vars=["roc_auc", "pr_auc", "oos_caught", "oos_rate"], var_name="kpi", value_name="value")
    long["kpi"] = long.kpi.map({"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "oos_caught": "OOS caught by top-20% flag",
                                "oos_rate": "Actual OOS rate"})
    line = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2.5).encode(
        x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("kpi:N", legend=alt.Legend(title=None, orient="bottom", labelLimit=300),
                        scale=alt.Scale(domain=["ROC-AUC", "PR-AUC", "OOS caught by top-20% flag", "Actual OOS rate"],
                                        range=[ACCENT, INK, "#2F6FAB", "#9CA3AF"])),
        tooltip=["month", "kpi", alt.Tooltip("value:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"y": [meta["alert_roc"][key]]})).mark_rule(color="#B91C1C", strokeDash=[4, 4]).encode(y="y:Q")
    g1, g2 = st.columns([2, 1], gap="large")
    with g1:
        st.markdown("**Monthly performance**")
        st.altair_chart((line + rule).properties(height=320), width="stretch")
        st.caption("Red dashed line: ROC-AUC alert level.")
    with g2:
        st.markdown("**Score drift (PSI)**")
        psi = alt.Chart(mon).mark_bar(color="#6B7280", cornerRadiusEnd=3).encode(
            x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("score_psi:Q", title=None, scale=alt.Scale(domain=[0, max(0.25, float(mon.score_psi.max()) * 1.2)])))
        st.altair_chart((psi + alt.Chart(pd.DataFrame({"y": [0.2]})).mark_rule(color="#B91C1C", strokeDash=[4, 4]).encode(y="y:Q"))
                        .properties(height=320), width="stretch")
        st.caption("Above 0.2 (red line) = the score pattern has shifted.")
    with st.expander("Monthly table"):
        show = mon.drop(columns=["model", "alert_level"], errors="ignore").rename(columns={
            "oos_rate": "OOS rate", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "share_flagged": "Share flagged",
            "oos_caught": "OOS caught", "oos_rate_flagged": "OOS rate among flagged", "score_psi": "PSI", "alert": "Alert"})
        st.dataframe(show, hide_index=True, width="stretch")
    st.markdown("**Retraining plan**")
    st.markdown(
        "* **Monthly:** run `refresh_pipeline.ipynb` on the newest FMCSA file. Carrier and county records are rebuilt "
        "and the new months appear here.\n"
        "* **Retrain** (retrain mode, split dates moved forward) when ROC-AUC stays more than 0.03 below its first month "
        "for two months in a row, PSI is above 0.2, or every six months at the latest.\n"
        "* **Replace the model only if** the new one scores higher on the new test period.")

# ------------------------------------------------------------------------------------------ about
else:
    header("Model card", "About the model",
           "Ranks roadside inspections by their chance of ending with an out-of-service (OOS) order, so inspectors can "
           "focus on the riskiest vehicles. It supports, and does not replace, the inspector's judgment.")
    full, pre = meta["test_overall"]["full"], meta["test_overall"]["prestop"]
    a, b = st.columns(2, gap="large")
    for col, k, m, uses in [(a, "prestop", pre, "Truck, location, time, carrier and county history. Used to choose which truck to inspect."),
                            (b, "full", full, "Everything above plus inspection level, same-level history and stop reason. Used once the inspection has started.")]:
        with col.container(border=True):
            st.markdown(f"#### {NAMES[k]}")
            st.caption(uses)
            x, y = st.columns(2)
            tile(x, "Test ROC-AUC", f"{m['roc_auc']:.3f}", "random = 0.500")
            tile(y, "Test PR-AUC", f"{m['pr_auc']:.3f}", f"random = {m['oos_rate']:.3f}")
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(f"""
**Data.** FMCSA Vehicle Inspection File (MCMIS), October 2023 – {mon_label(meta['data_end'])}.
Training: {TRAIN_TXT}. Test, never used for training: {TEST_TXT}.

**Method.** LightGBM gradient boosting with balanced class weights, chosen over logistic regression and random forest.

**Carrier and county history.** Built only from inspections **before** the inspection day: earlier OOS, vehicle and
driver OOS rates, violations per inspection, last 90 and 365 days, last three inspection days, the record at the same
inspection level, and the county's OOS rate. Rates are smoothed toward the national average
({meta['M']} inspections for carriers, {meta['M_LOC']} for counties).
""")
    with b:
        st.markdown(f"""
**Risk tiers.** Cut-offs for the riskiest 10%, 20% and 50% come from {CAL_TXT}. The raw score is not a probability
(class weights push it up), so the app shows tiers and percentiles.

**Assumptions and limits**
* Carrier records stop at {meta['data_end']}; last-90/365-day counts are as of that day.
* Unknown USDOT numbers are scored like new carriers; unknown counties use the state's records.
* OOS is an inspection outcome, not crash risk, and reflects past enforcement choices.
* The score should never be the only reason to stop or not stop a vehicle.
""")
