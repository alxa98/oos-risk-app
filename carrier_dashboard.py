"""Carrier dashboard page of the OOS Risk Screener.

Search a carrier by USDOT number or name and see its inspection history; without a carrier, a national overview with
leaderboards. Reads the compact inspection files in assets/ with DuckDB, one USDOT range at a time, so memory stays low.
"""
import json
import os

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

import oos_core as core

# Tile-grid map of the US (column, row)
GRID = {"AK": (0, 0), "ME": (11, 0), "VT": (10, 1), "NH": (11, 1),
        "WA": (1, 2), "ID": (2, 2), "MT": (3, 2), "ND": (4, 2), "MN": (5, 2), "IL": (6, 2), "WI": (7, 2), "MI": (8, 2),
        "NY": (9, 2), "RI": (10, 2), "MA": (11, 2),
        "OR": (1, 3), "NV": (2, 3), "WY": (3, 3), "SD": (4, 3), "IA": (5, 3), "IN": (6, 3), "OH": (7, 3), "PA": (8, 3),
        "NJ": (9, 3), "CT": (10, 3),
        "CA": (1, 4), "UT": (2, 4), "CO": (3, 4), "NE": (4, 4), "MO": (5, 4), "KY": (6, 4), "WV": (7, 4), "VA": (8, 4),
        "MD": (9, 4), "DE": (10, 4),
        "AZ": (2, 5), "NM": (3, 5), "KS": (4, 5), "AR": (5, 5), "TN": (6, 5), "NC": (7, 5), "SC": (8, 5), "DC": (9, 5),
        "OK": (4, 6), "LA": (5, 6), "MS": (6, 6), "AL": (7, 6), "GA": (8, 6),
        "HI": (0, 7), "TX": (4, 7), "FL": (9, 7)}
LEVEL_ORDER = ["I", "II", "III", "V", "Other"]
SIZE_BANDS = [(5, 19, "5–19"), (20, 99, "20–99"), (100, 999, "100–999"), (1000, 10 ** 9, "1,000+")]


@st.cache_resource(show_spinner="Loading carrier dashboard…")
def _assets():
    folder = core.ASSETS
    info = json.load(open(os.path.join(folder, "dashboard.json")))
    p = os.path.join(folder, "carrier_names.parquet")
    names = pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame(columns=["dot_number", "carrier_name"])
    names["dot_number"] = names["dot_number"].astype("Int64")
    nat_m = pd.read_parquet(os.path.join(folder, "national_monthly.parquet"))
    nat_l = pd.read_parquet(os.path.join(folder, "national_level.parquet"))
    states = pd.read_parquet(os.path.join(folder, "state_summary.parquet"))
    return info, names, nat_m, nat_l, states, duckdb.connect()


@st.cache_data(max_entries=64, show_spinner=False)
def _records(dot):
    info, _, _, _, _, con = _assets()
    part = next((b for b in info["parts"] if b["min_dot"] <= dot <= b["max_dot"]), None)
    if part is None:
        return pd.DataFrame()
    df = con.cursor().execute("SELECT * FROM read_parquet(?) WHERE dot_number = ? ORDER BY insp_date",
                              [os.path.join(core.ASSETS, part["file"]), int(dot)]).df()
    df["insp_date"] = pd.to_datetime(df["insp_date"])
    return df


def _back():
    for k in ("dash_dot", "lb_risk", "lb_big"):
        st.session_state.pop(k, None)
    st.session_state["dash_q"] = ""


def _pct(x):
    return "–" if x is None or pd.isna(x) else f"{x:.1%}"


def _rate(num, den):
    den = float(den)
    return float(num) / den if den > 0 else np.nan


def _tile_map(df, value, title, fmt, scheme_range, tooltip_extra):
    d = df[df.state.isin(GRID)].copy()
    d["col"] = d.state.map(lambda s: GRID[s][0]); d["row"] = d.state.map(lambda s: GRID[s][1])
    base = alt.Chart(d).encode(x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None))
    tiles = base.mark_rect(cornerRadius=5, stroke="white", strokeWidth=2).encode(
        color=alt.condition(alt.datum[value] > 0,
                            alt.Color(f"{value}:Q", title=title, scale=alt.Scale(range=scheme_range, interpolate="rgb"),
                                      legend=alt.Legend(orient="bottom", format=fmt, gradientLength=220, titleFontSize=11)),
                            alt.value("#F3F4F6")),
        tooltip=[alt.Tooltip("state:N", title="State"), alt.Tooltip(f"{value}:Q", title=title, format=fmt)] + tooltip_extra)
    labels = base.mark_text(fontSize=11, fontWeight=600).encode(
        text="state:N", color=alt.condition(alt.datum[value] > float(d[value].quantile(0.6)) if len(d) else alt.datum[value] > 0,
                                            alt.value("white"), alt.value("#1F2328")))
    return (tiles + labels).properties(height=330).configure_view(stroke=None)


def render(g):
    """g: the app's globals (header, tile, TIERS, score_frame, meta, carriers, SNAP, CAL_TXT, colors)."""
    header, tile, TIERS, ACCENT, INK, MUTED = g["header"], g["tile"], g["TIERS"], g["ACCENT"], g["INK"], g["MUTED"]
    meta, carriers, SNAP = g["meta"], g["carriers"], g["SNAP"]
    try:
        info, names, nat_m, nat_l, states, _ = _assets()
    except FileNotFoundError:
        header("Explore carriers", "Carrier dashboard", "")
        st.warning("Dashboard files are missing. Run build_dashboard_assets.ipynb and upload the new files in assets/.")
        return
    nat = info["national"]
    car = carriers.merge(names, on="dot_number", how="left")

    header("Explore carriers", "Carrier dashboard",
           "Search a carrier by USDOT number or name to see its full inspection history, how it compares with the "
           "national average and with similar carriers, and its current risk tier. Without a search, the national overview "
           "and leaderboards are shown.")

    # ---------------- search ----------------
    s1, s2 = st.columns([3, 2], gap="large")
    q = s1.text_input("Search carrier", placeholder="USDOT number (e.g. 1234567) or part of a carrier name",
                      key="dash_q").strip()
    if q:
        if q.isdigit():
            st.session_state["dash_dot"] = int(q)
        else:
            m = car[car.carrier_name.fillna("").str.contains(q, case=False, regex=False)].sort_values("n", ascending=False).head(30)
            if m.empty:
                s2.info("No carrier name matches.")
            else:
                pick = s2.selectbox("Matching carriers", m.dot_number.tolist(),
                                    format_func=lambda d: f"{m.set_index('dot_number').carrier_name[d]} · USDOT {d} "
                                                          f"· {int(m.set_index('dot_number').n[d]):,} insp.")
                st.session_state["dash_dot"] = int(pick)
    dot = st.session_state.get("dash_dot")

    # ======================= national overview =======================
    if dot is None:
        a, b, c, d = st.columns(4)
        tile(a, "Inspections", f"{nat['inspections']:,}", f"{pd.Timestamp(nat['first_date']):%b %Y} – {pd.Timestamp(nat['last_date']):%b %Y}")
        tile(b, "Carriers inspected", f"{nat['carriers']:,}", "unique USDOT numbers")
        tile(c, "National OOS rate", _pct(nat["oos_rate"]), "any OOS")
        tile(d, "Vehicle / driver OOS", f"{nat['veh_rate']:.0%} / {nat['drv_rate']:.0%}", "of inspections that check them")
        st.write("")
        g1, g2 = st.columns([3, 2], gap="large")
        with g1:
            st.markdown("**National trend**")
            nm = nat_m.copy()
            bars = alt.Chart(nm).mark_bar(color="#E5E7EB", cornerRadiusEnd=2).encode(
                x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=True)),
                y=alt.Y("inspections:Q", title="Inspections", axis=alt.Axis(format="~s", titleColor=MUTED)),
                tooltip=["month", alt.Tooltip("inspections:Q", format=",")])
            line = alt.Chart(nm).mark_line(color=ACCENT, strokeWidth=3, point=alt.OverlayMarkDef(color=ACCENT, size=30)).encode(
                x="month:N", y=alt.Y("oos_rate:Q", title="OOS rate", axis=alt.Axis(format=".0%", titleColor=ACCENT)),
                tooltip=["month", alt.Tooltip("oos_rate:Q", format=".1%", title="OOS rate")])
            st.altair_chart(alt.layer(bars, line).resolve_scale(y="independent").properties(height=330), width="stretch")
            st.caption("Grey bars: inspections per month. Orange line: share placed out of service.")
        with g2:
            st.markdown("**OOS rate by state**")
            st.altair_chart(_tile_map(states, "oos_rate", "OOS rate", ".0%", ["#FED7AA", "#F97316", "#9A3412"],
                                      [alt.Tooltip("inspections:Q", format=",", title="Inspections")]), width="stretch")
            st.caption("Hover a state for details. Territories and non-US states are not drawn.")

        st.markdown("**Leaderboards** · click a row to open the carrier")
        recent = car[car.n365 >= 20].assign(rate365=lambda x: x.oos365 / x.n365)
        t1, t2 = st.tabs(["Highest OOS rate, last 365 days (20+ inspections)", "Most inspected carriers"])
        boards = [(t1, recent.sort_values(["rate365", "n365"], ascending=False).head(25), "lb_risk"),
                  (t2, car.assign(rate365=lambda x: x.oos365 / x.n365.replace(0, np.nan)).sort_values("n", ascending=False).head(25), "lb_big")]
        for tab, df, key in boards:
            with tab:
                show = pd.DataFrame({"USDOT": df.dot_number.astype(str).values, "Carrier": df.carrier_name.fillna("–").values,
                                     "Inspections (365 days)": df.n365.values, "OOS rate (365 days)": (df.rate365 * 100).values,
                                     "Inspections (all)": df.n.values, "OOS rate (all)": (df.oos / df.n * 100).values})
                ev = st.dataframe(show, hide_index=True, width="stretch", height=380, on_select="rerun",
                                  selection_mode="single-row", key=key,
                                  column_config={"OOS rate (365 days)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                                                 "OOS rate (all)": st.column_config.NumberColumn(format="%.1f%%"),
                                                 "Inspections (all)": st.column_config.NumberColumn(format="localized")})
                rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
                if rows:
                    st.session_state["dash_dot"] = int(df.iloc[rows[0]].dot_number)
                    st.rerun()
        return

    # ======================= one carrier =======================
    r_all = _records(int(dot))
    crow = car[car.dot_number == int(dot)]
    name = crow.carrier_name.iloc[0] if len(crow) and pd.notna(crow.carrier_name.iloc[0]) else None
    top = st.columns([6, 1])
    top[0].markdown(f'<div style="font-size:1.6rem;font-weight:800;color:{INK};line-height:1.2">{name or "Carrier"}</div>'
                    f'<div style="color:{MUTED};margin-bottom:.6rem">USDOT {dot}</div>', unsafe_allow_html=True)
    top[1].button("← Overview", width="stretch", on_click=_back)
    if r_all.empty:
        st.info("No inspections found for this USDOT number in the data.")
        return

    # filters
    f1, f2, f3 = st.columns([2, 1.3, 1.3], gap="medium")
    dmin, dmax = r_all.insp_date.min().date(), r_all.insp_date.max().date()
    rng = f1.slider("Date range", min_value=dmin, max_value=max(dmax, dmin + pd.Timedelta(days=1)),
                    value=(dmin, max(dmax, dmin + pd.Timedelta(days=1))), format="MMM YYYY") if dmin < dmax else (dmin, dmax)
    st_opts = r_all.report_state.value_counts().index.tolist()
    sel_states = f2.multiselect("States", st_opts, placeholder="All states")
    lv_opts = [l for l in LEVEL_ORDER if l in set(r_all.insp_level)]
    sel_lv = f3.multiselect("Inspection levels", lv_opts, placeholder="All levels")
    r = r_all[(r_all.insp_date.dt.date >= rng[0]) & (r_all.insp_date.dt.date <= rng[1])]
    if sel_states: r = r[r.report_state.isin(sel_states)]
    if sel_lv: r = r[r.insp_level.isin(sel_lv)]
    if r.empty:
        st.info("No inspections match these filters.")
        return

    # risk tier now (before-stop model, typical inspection for this carrier, unfiltered)
    st_mode = r_all.report_state.mode().iloc[0]
    cty = r_all[r_all.report_state == st_mode].county.dropna()
    req = pd.DataFrame([{"dot_number": int(dot), "insp_date": SNAP, "report_state": st_mode,
                         "county_code": cty.mode().iloc[0] if len(cty) else None, "start_hour": 10,
                         "weight_class": r_all.weight_class.mode().iloc[0], "hazmat_placard": r_all.hazmat_placard.mode().iloc[0],
                         "facility": r_all.facility.mode().iloc[0], "interstate": int(r_all.interstate.mode().iloc[0])}])
    _, _, t, pct = g["score_frame"](req, "prestop")
    tname, advice, fg, bg = TIERS[t[0]]

    n = len(r); oos = _rate(r.oos.sum(), n)
    veh, drv = _rate(r.veh_oos.sum(), r.veh_pop.sum()), _rate(r.drv_oos.sum(), r.drv_pop.sum())
    hz = _rate(r[r.hz_pop == 1].hz_oos.sum(), r.hz_pop.sum())
    last = r_all.iloc[-1]
    k0, k1, k2, k3, k4 = st.columns([1.35, 1, 1, 1, 1])
    k0.markdown(f'<div class="tile" style="background:{bg}"><div class="lbl" style="color:{fg}">Risk tier today</div>'
                f'<div class="val" style="color:{fg}">{tname}</div><div class="sub" style="color:{fg}">'
                f'riskier than {float(pct[0]):.0f}% · {advice.lower()}</div></div>', unsafe_allow_html=True)
    tile(k1, "Inspections", f"{n:,}", f"{r.insp_date.min():%b %Y} – {r.insp_date.max():%b %Y}")
    diff = (oos - nat["oos_rate"]) * 100
    tile(k2, "OOS rate", _pct(oos), f"{'▲' if diff > 0 else '▼'} {abs(diff):.1f} pts vs national {nat['oos_rate']:.1%}")
    pc = lambda x: "–" if np.isnan(x) else f"{x:.0%}"
    tile(k3, "Vehicle / driver OOS", f"{pc(veh)} / {pc(drv)}", f"national {nat['veh_rate']:.0%} / {nat['drv_rate']:.0%}")
    tile(k4, "Last inspection", "OOS" if last.oos == 1 else "Not OOS",
         f"{last.insp_date:%b %d, %Y} · {last.report_state} · Level {last.insp_level}")
    st.caption(f"Risk tier uses the before-stop model for this carrier's typical inspection ({st_mode}, {req.weight_class[0]} lb, "
               f"{req.facility[0].lower()}) as of {SNAP:%b %d, %Y}, with all its history. The other figures follow the filters.")
    st.write("")

    # monthly trend
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        quarterly = n < 300   # small carriers: quarters, so the line is not just 0% / 100%
        st.markdown(f"**Inspections and OOS rate by {'quarter' if quarterly else 'month'}**")
        per = r.insp_date.dt.to_period("Q" if quarterly else "M").astype(str)
        mm = r.assign(month=per).groupby("month").agg(inspections=("oos", "size"), oos_rate=("oos", "mean")).reset_index()
        nq = nat_m.assign(month=pd.PeriodIndex(nat_m.month, freq="M").asfreq("Q").astype(str) if quarterly else nat_m.month)
        nq = nq.groupby("month").apply(lambda x: np.average(x.oos_rate, weights=x.inspections), include_groups=False).rename("national").reset_index()
        mm = mm.merge(nq, on="month", how="left")
        bars = alt.Chart(mm).mark_bar(color="#E5E7EB", cornerRadiusEnd=2).encode(
            x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=True)),
            y=alt.Y("inspections:Q", title="Inspections", axis=alt.Axis(titleColor=MUTED, tickMinStep=1)),
            tooltip=["month", "inspections"])
        long = mm.melt(id_vars="month", value_vars=["oos_rate", "national"], var_name="series", value_name="rate")
        long["series"] = long.series.map({"oos_rate": "This carrier", "national": "National"})
        lines = alt.Chart(long).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=35)).encode(
            x="month:N", y=alt.Y("rate:Q", title="OOS rate", axis=alt.Axis(format=".0%", titleColor=ACCENT), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("series:N", scale=alt.Scale(domain=["This carrier", "National"], range=[ACCENT, "#6B7280"]),
                            legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=["This carrier", "National"], range=[[1, 0], [5, 4]]), legend=None),
            tooltip=["month", "series", alt.Tooltip("rate:Q", format=".1%")])
        st.altair_chart(alt.layer(bars, lines).resolve_scale(y="independent").properties(height=320), width="stretch")
    with c2:
        st.markdown("**OOS rate by inspection level**")
        lv = r.groupby("insp_level").agg(inspections=("oos", "size"), rate=("oos", "mean")).reset_index().assign(who="This carrier")
        nl = nat_l.rename(columns={"oos_rate": "rate"})[["insp_level", "rate", "inspections"]].assign(who="National")
        nl = nl[nl.insp_level.isin(lv.insp_level)]
        both = pd.concat([lv, nl], ignore_index=True)
        ch = alt.Chart(both).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("insp_level:N", title=None, sort=LEVEL_ORDER, axis=alt.Axis(labelExpr="'Level ' + datum.value")),
            yOffset=alt.YOffset("who:N", sort=["This carrier", "National"]),
            x=alt.X("rate:Q", title=None, axis=alt.Axis(format=".0%")),
            color=alt.Color("who:N", scale=alt.Scale(domain=["This carrier", "National"], range=[ACCENT, "#D1D5DB"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["who", "insp_level", alt.Tooltip("rate:Q", format=".1%"), alt.Tooltip("inspections:Q", format=",")])
        st.altair_chart(ch.properties(height=320), width="stretch")

    # where, peers, OOS type
    c3, c4 = st.columns([3, 2], gap="large")
    with c3:
        st.markdown("**Where it was inspected**")
        sd = r.groupby("report_state").agg(inspections=("oos", "size"), oos_rate=("oos", "mean")).reset_index().rename(columns={"report_state": "state"})
        allst = pd.DataFrame({"state": list(GRID)}).merge(sd, on="state", how="left").fillna({"inspections": 0})
        st.altair_chart(_tile_map(allst.assign(inspections=allst.inspections.astype(float)), "inspections", "Inspections", ",.0f",
                                  ["#FED7AA", "#F97316", "#9A3412"],
                                  [alt.Tooltip("oos_rate:Q", format=".1%", title="OOS rate")]), width="stretch")
        other = sd[~sd.state.isin(GRID)]
        if len(other):
            st.caption("Also inspected in: " + ", ".join(f"{s} ({int(n_)})" for s, n_ in zip(other.state, other.inspections)))
    with c4:
        st.markdown("**Compared with similar-size carriers**")
        cn = int(crow.n.iloc[0]) if len(crow) else len(r_all)
        band = next((b for b in SIZE_BANDS if b[0] <= cn <= b[1]), None)
        if band is None:
            st.info("Fewer than 5 inspections: too few to compare with other carriers.")
        else:
            peers = carriers[(carriers.n >= band[0]) & (carriers.n <= band[1])]
            pr = (peers.oos / peers.n).to_numpy()
            mine = float(crow.oos.iloc[0] / crow.n.iloc[0]) if len(crow) else oos
            worse_than = float((pr < mine).mean() * 100)
            hist = pd.DataFrame({"rate": np.clip(pr, 0, 1)})
            hch = alt.Chart(hist).mark_bar(color="#D1D5DB").encode(
                x=alt.X("rate:Q", bin=alt.Bin(step=0.05, extent=[0, 1]), title="All-time OOS rate", axis=alt.Axis(format=".0%")),
                y=alt.Y("count():Q", title="Carriers"))
            rule = alt.Chart(pd.DataFrame({"rate": [mine]})).mark_rule(color=ACCENT, strokeWidth=3).encode(
                x="rate:Q", tooltip=[alt.Tooltip("rate:Q", format=".1%", title="This carrier")])
            st.altair_chart((hch + rule).properties(height=240), width="stretch")
            st.caption("Grey bars: carriers of similar size by OOS rate. Orange line: this carrier.")
            st.markdown(f"Higher OOS rate than **{worse_than:.0f}%** of the {len(peers):,} carriers with {band[2]} inspections.")
        st.markdown("**OOS by type**")
        ty = pd.DataFrame({"type": ["Vehicle", "Driver", "Hazmat"] * 2,
                           "who": ["This carrier"] * 3 + ["National"] * 3,
                           "rate": [veh, drv, hz, nat["veh_rate"], nat["drv_rate"], nat["hz_rate"]]}).dropna()
        tch = alt.Chart(ty).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("type:N", title=None, sort=["Vehicle", "Driver", "Hazmat"]), yOffset=alt.YOffset("who:N", sort=["This carrier", "National"]),
            x=alt.X("rate:Q", title=None, axis=alt.Axis(format=".0%")),
            color=alt.Color("who:N", scale=alt.Scale(domain=["This carrier", "National"], range=[ACCENT, "#D1D5DB"]), legend=None),
            tooltip=["who", "type", alt.Tooltip("rate:Q", format=".1%")])
        st.altair_chart(tch.properties(height=150), width="stretch")

    # inspection log
    st.markdown("**Inspection log**")
    log = r.sort_values("insp_date", ascending=False)
    show = pd.DataFrame({"Date": log.insp_date.dt.date, "State": log.report_state, "County": log.county, "Level": log.insp_level,
                         "Site": log.facility, "Weight": log.weight_class, "Result": np.where(log.oos == 1, "OOS", "Not OOS"),
                         "Vehicle OOS": np.where(log.veh_pop == 1, np.where(log.veh_oos == 1, "Yes", "No"), "–"),
                         "Driver OOS": np.where(log.drv_pop == 1, np.where(log.drv_oos == 1, "Yes", "No"), "–"),
                         "Violations": log.viol})
    l1, l2 = st.columns([4, 1])
    l1.caption(f"{len(show):,} inspections match the filters" + (" · showing the latest 1,000" if len(show) > 1000 else ""))
    l2.download_button("Download log (CSV)", show.to_csv(index=False).encode(), f"carrier_{dot}_inspections.csv", "text/csv", width="stretch")
    st.dataframe(show.head(1000), hide_index=True, width="stretch", height=360,
                 column_config={"Result": st.column_config.TextColumn(width="small"), "Violations": st.column_config.NumberColumn(width="small")})
