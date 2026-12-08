"""
BioEthanol AI — Bioethanol Yield Prediction System (Streamlit)
Run:  streamlit run app.py
"""
import itertools
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CLEAN_CSV, FEATURES_CSV, FIGURES, METRICS_JSON, MODELS, RAW_XLSX
from src.knowledge_base import ENZYMES, FERMENTATION_MODES, ORGANISMS, PRETREATMENTS, SUBSTRATES, THEORETICAL_YIELD, ctmi
from src.predictor import default_inputs, load_artifacts, predict, predict_batch, sweep

st.set_page_config(page_title="BioEthanol AI", page_icon="🌿", layout="wide")

GREEN, ORANGE, RED = "#1b6b4f", "#e08a1e", "#c0392b"
CLASS_COLOR = {"Low": RED, "Medium": ORANGE, "High": "#2e8b57"}
LEVEL_STYLE = {"critical": ("🛑", "#fdecea", RED), "warning": ("⚠️", "#fff4e5", ORANGE),
               "info": ("ℹ️", "#eaf2fb", "#2f6fae"), "success": ("✅", "#e9f7ef", "#2e8b57")}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#0f4a36 0%,#1b6b4f 55%,#2f9e7a 100%); color:white; padding:26px 30px;
       border-radius:16px; margin-bottom:18px;}
.hero h1 {color:white; margin:0 0 6px 0; font-size:2.0rem;}
.hero p {color:#dff5ea; margin:0; font-size:1.02rem;}
.kpi {background:white; border:1px solid #dbe9e2; border-radius:14px; padding:14px 16px; text-align:center;
      box-shadow:0 1px 3px rgba(0,0,0,.04);}
.kpi .v {font-size:1.7rem; font-weight:700; color:#1b6b4f;}
.kpi .l {font-size:.82rem; color:#5d6f67; text-transform:uppercase; letter-spacing:.04em;}
.alert {border-radius:10px; padding:11px 14px; margin-bottom:9px; border-left:5px solid;}
.alert b {font-size:.98rem;}
.alert div {font-size:.88rem; margin-top:3px; color:#33413b;}
[data-testid="stMetricValue"] {font-size:1.45rem;}
.badge {display:inline-block; padding:6px 16px; border-radius:20px; color:white; font-weight:700; font-size:1.05rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def artifacts():
    return load_artifacts()


@st.cache_data
def data():
    clean = pd.read_csv(CLEAN_CSV)
    feats = pd.read_csv(FEATURES_CSV)
    raw = pd.read_excel(RAW_XLSX).iloc[:172]
    return raw, clean, feats


@st.cache_data
def papers():
    """One row per research paper, counted straight from the dataset's 'Research paper link' column."""
    raw = data()[0]
    raw = raw[raw["agent_name"].notna() | raw["ethanol_concentration"].notna()]
    links = raw["Research paper link"].astype(str).str.strip()
    links = links[~links.str.lower().isin(["", "nan", "nr", "original paper"])]
    tbl = links.value_counts().rename_axis("Paper link").reset_index(name="Experiments")
    tbl.insert(0, "#", range(1, len(tbl) + 1))
    return tbl


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)


def show_alerts(warnings):
    for level, title, msg in warnings:
        icon, bg, border = LEVEL_STYLE[level]
        st.markdown(f'<div class="alert" style="background:{bg};border-color:{border}"><b>{icon} {title}</b>'
                    f'<div>{msg}</div></div>', unsafe_allow_html=True)


def gauge(value, cap):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": " g/L", "font": {"size": 40}},
        gauge={"axis": {"range": [0, max(100, cap * 1.05)]}, "bar": {"color": GREEN, "thickness": 0.3},
               "steps": [{"range": [0, 10], "color": "#f8d7d3"}, {"range": [10, 40], "color": "#fde7c8"},
                         {"range": [40, max(100, cap * 1.05)], "color": "#d4efdf"}],
               "threshold": {"line": {"color": RED, "width": 3}, "value": cap}}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=0))
    return fig


# ======================================================================== input form
def input_panel(prefix="p", inp=None):
    inp = inp or default_inputs()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 🌾 Feedstock")
        sub = st.selectbox("Substrate", list(SUBSTRATES), index=list(SUBSTRATES).index(inp["substrate"]), key=prefix + "sub")
        s = SUBSTRATES[sub]
        st.caption(f"Category: **{s['category']}** · polymer: **{s['polymer']}** · pentose fraction ≈ {s['xyl']:.0%}")
        pre = st.selectbox("Pretreatment", list(PRETREATMENTS), index=list(PRETREATMENTS).index(inp["pretreatment"]), key=prefix + "pre")
        detox = st.checkbox("Hydrolysate detoxified (overliming / charcoal / resin)", value=inp["detoxified"], key=prefix + "detox")
        sugar = st.number_input("Initial fermentable sugar (g/L)", 5.0, 350.0, float(s["sugar_gL"]), 5.0, key=prefix + "sugar" + sub)
        solids = st.slider("Solids loading (% w/v)", 0.0, 35.0, float(s["solids"]), 0.5, key=prefix + "solids" + sub)
    with c2:
        st.markdown("##### 🧪 Enzyme & organism")
        enz = st.selectbox("Hydrolytic enzyme", list(ENZYMES), index=list(ENZYMES).index(inp["enzyme"]), key=prefix + "enz")
        e = ENZYMES[enz]
        fpu = st.slider("Enzyme loading (FPU/g or U/g)", 0.0, 60.0, float(e["fpu_default"] or (10.0 if enz != "None" else 0.0)), 1.0,
                        key=prefix + "fpu" + enz, disabled=enz == "None")
        org = st.selectbox("Fermenting organism", list(ORGANISMS), index=list(ORGANISMS).index(inp["organism"]), key=prefix + "org")
        o = ORGANISMS[org]
        st.caption(f"Optimum **{o['T_opt']} °C** (range {o['T_min']}–{o['T_max']}) · pH **{o['pH_opt']}** "
                   f"({o['pH_min']}–{o['pH_max']}) · xylose: **{'yes' if o['xylose'] else 'no'}** · tolerance ≈ {o['eth_tol']} g/L")
        mode = st.selectbox("Fermentation strategy", list(FERMENTATION_MODES), index=list(FERMENTATION_MODES).index(inp["mode"]), key=prefix + "mode")
        n1, n2 = st.columns(2)
        nutr = n1.checkbox("Nutrient supplement", value=inp["nutrients"], key=prefix + "nutr")
        immob = n2.checkbox("Immobilized cells", value=inp["immobilized"], key=prefix + "imm")
    with c3:
        st.markdown("##### 🌡️ Process conditions")
        T = st.slider("Temperature (°C)", 15.0, 70.0, float(inp["temperature"]), 0.5, key=prefix + "T")
        pH = st.slider("pH", 2.5, 8.5, float(inp["pH"]), 0.1, key=prefix + "pH")
        time_h = st.slider("Fermentation time (h)", 6.0, 240.0, float(inp["time_h"]), 2.0, key=prefix + "time")
        inoc = st.slider("Inoculum size (% v/v)", 0.5, 25.0, float(inp["inoculum_pct"]), 0.5, key=prefix + "inoc")
        rpm = st.slider("Agitation (rpm)", 0.0, 300.0, float(inp["agitation_rpm"]), 10.0, key=prefix + "rpm")
    return dict(substrate=sub, pretreatment=pre, detoxified=detox, enzyme=enz, enzyme_loading=fpu, organism=org, mode=mode,
                temperature=T, pH=pH, time_h=time_h, sugar_gL=sugar, solids_pct=solids, inoculum_pct=inoc,
                agitation_rpm=rpm, nutrients=nutr, engineered=False, immobilized=immob)


# ======================================================================== pages
def page_home():
    _, clean, feats = data()
    _, _, _, m = artifacts()
    st.markdown('<div class="hero"><h1>🌿 BioEthanol AI</h1><p>Machine-learning platform that predicts bioethanol titer, yield '
                'and fermentation efficiency for lignocellulosic, sugar and starch feedstocks fermented by Saccharomyces and '
                'non-Saccharomyces organisms, and flags process risks before you run the experiment.</p></div>', unsafe_allow_html=True)
    c = st.columns(5)
    kpi(c[0], m["n_records"], "experiments used")
    kpi(c[1], len(papers()), "research papers")
    kpi(c[2], len(SUBSTRATES), "substrates")
    kpi(c[3], len(ORGANISMS), "organisms")
    kpi(c[4], len(ENZYMES) - 1, "enzymes")
    st.caption(f"Dataset: {len(data()[0].dropna(subset=['agent_name']))} experiments from **{len(papers())} research papers**. "
               f"{m['n_records']} experiments (from {m['n_papers']} papers) report an ethanol titer and are used to train the models. "
               "See the full paper list on the **Datasets** page.")
    st.write("")
    a, b = st.columns([1.3, 1])
    with a:
        st.subheader("What the system does")
        st.markdown(f"""
- **Predicts** ethanol titer (g/L), yield (g/g), % of theoretical yield, productivity (g/L/h) and alcohol % v/v.
- **Classifies** the design as **Low / Medium / High** yield (thresholds 10 and 40 g/L).
- **Warns** about temperatures above the organism maximum, pH out of range, enzyme–substrate mismatch, non-fermentable pentoses,
  inhibitors from harsh pretreatment, osmotic stress, ethanol toxicity, and low or high yield outcomes.
- **Explores combinations**: rank every substrate × enzyme × organism design in one click.
- **Optimises** temperature, pH and time for a chosen design.

**Best regression model:** {m['best_regressor']} · test R² = {m['best_regressor_test']['R2']:.2f},
MAE = {m['best_regressor_test']['MAE']:.1f} g/L.  **Best classifier:** {m['best_classifier']}
(test accuracy {m['classification_report']['accuracy']:.0%}).
""")
    with b:
        st.image(str(FIGURES / "22_hybrid_architecture.png"), width="stretch")
    st.image(str(FIGURES / "21_methodology_pipeline.png"), width="stretch")


def page_predict():
    st.title("🔬 Yield prediction")
    st.caption("Design a fermentation. Every change re-runs the hybrid model and the risk engine.")
    with st.container(border=True):
        inp = input_panel("p")
    r = predict(inp)
    st.divider()
    l, mid, rgt = st.columns([1.05, 1, 1.15])
    with l:
        st.markdown("#### Predicted ethanol titer")
        st.plotly_chart(gauge(r["titer"], r["cap"]), width="stretch")
        st.markdown(f'<span class="badge" style="background:{CLASS_COLOR[r["klass"]]}">{r["klass"]} yield</span>'
                    f'&nbsp; 90% interval: <b>{r["low"]:.1f} – {r["high"]:.1f} g/L</b>', unsafe_allow_html=True)
        st.caption("Red marker = physical maximum (0.511 g/g × sugar, limited by the organism's ethanol tolerance).")
    with mid:
        st.markdown("#### Key outputs")
        a, b = st.columns(2)
        a.metric("Yield", f"{r['yield_gg']:.3f} g/g")
        b.metric("Theoretical efficiency", f"{r['efficiency_pct']:.0f} %")
        a.metric("Productivity", f"{r['productivity']:.2f} g/L/h")
        b.metric("Alcohol content", f"{r['abv']:.2f} % v/v")
        a.metric("ML base estimate", f"{r['ml_titer']:.1f} g/L")
        b.metric("Process factor", f"× {r['correction']:.2f}")
        p = r["clf_proba"]
        fig = go.Figure(go.Bar(x=list(p.values()), y=list(p.keys()), orientation="h",
                               marker_color=[CLASS_COLOR[k] for k in p], text=[f"{v:.0%}" for v in p.values()]))
        fig.update_layout(height=170, margin=dict(l=0, r=0, t=26, b=0), title="ML classifier probability (before correction)", xaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
    with rgt:
        st.markdown("#### Process risk assessment")
        show_alerts(r["warnings"])

    st.divider()
    st.markdown("#### Sensitivity analysis")
    o = ORGANISMS[inp["organism"]]
    t1, t2, t3, t4 = st.tabs(["Temperature", "pH", "Fermentation time", "Correction factors"])
    with t1:
        sw = sweep(inp, "temperature", np.arange(15, 70.5, 1.5))
        st.plotly_chart(sweep_chart(sw, "Temperature (°C)", inp["temperature"], (o["T_opt"] - 3, o["T_opt"] + 3), o["T_max"]),
                        width="stretch")
    with t2:
        sw = sweep(inp, "pH", np.arange(2.5, 8.6, 0.25))
        st.plotly_chart(sweep_chart(sw, "pH", inp["pH"], (o["pH_opt"] - 0.5, o["pH_opt"] + 0.5), None), width="stretch")
    with t3:
        sw = sweep(inp, "time_h", np.arange(6, 241, 6))
        st.plotly_chart(sweep_chart(sw, "Time (h)", inp["time_h"], None, None), width="stretch")
    with t4:
        f = r["factors"]
        fig = go.Figure(go.Bar(x=list(f.keys()), y=list(f.values()), marker_color=[GREEN if v > 0.9 else ORANGE if v > 0.6 else RED for v in f.values()],
                               text=[f"{v:.2f}" for v in f.values()], textposition="outside"))
        fig.update_layout(yaxis_range=[0, 1.15], height=340, title="Bioprocess correction factors (1.0 = no penalty)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Final titer = min( ML estimate × product of factors , physical cap ).")
    rep = pd.DataFrame([{**inp, "predicted_titer_gL": round(r["titer"], 2), "yield_class": r["klass"], "yield_gg": round(r["yield_gg"], 3),
                         "efficiency_pct": round(r["efficiency_pct"], 1), "productivity_gLh": round(r["productivity"], 3),
                         "warnings": " | ".join(f"[{l.upper()}] {t}" for l, t, _ in r["warnings"])}])
    st.download_button("⬇️ Download prediction (CSV)", rep.to_csv(index=False), "bioethanol_prediction.csv", "text/csv")


def sweep_chart(sw, xlabel, current, band, tmax):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sw.value, y=sw.high, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sw.value, y=sw.low, fill="tonexty", fillcolor="rgba(27,107,79,0.15)", line=dict(width=0),
                             name="90% interval"))
    fig.add_trace(go.Scatter(x=sw.value, y=sw.titer, line=dict(color=GREEN, width=3), name="Hybrid prediction"))
    fig.add_trace(go.Scatter(x=sw.value, y=sw.ml, line=dict(color="#888", dash="dot"), name="ML only"))
    if band:
        fig.add_vrect(x0=band[0], x1=band[1], fillcolor="#2e8b57", opacity=0.12, line_width=0, annotation_text="optimum")
    if tmax:
        fig.add_vline(x=tmax, line_color=RED, line_dash="dash", annotation_text="T max")
    fig.add_vline(x=current, line_color=ORANGE, annotation_text="current")
    fig.update_layout(height=360, xaxis_title=xlabel, yaxis_title="Ethanol titer (g/L)", margin=dict(t=30), legend=dict(orientation="h", y=1.12))
    return fig


def page_explorer():
    st.title("⚗️ Combination explorer")
    st.caption("Select several substrates, enzymes and organisms; every combination is predicted and ranked.")
    d = default_inputs()
    with st.container(border=True):
        a, b, c = st.columns(3)
        subs = a.multiselect("Substrates", list(SUBSTRATES), ["Sugarcane bagasse (pretreated solids)", "Sugarcane molasses",
                                                              "Sugarcane bagasse hemicellulosic hydrolysate", "Corncob", "Sweet potato"])
        enzs = b.multiselect("Enzymes", list(ENZYMES), ["None", "Cellic CTec2 (Novozymes)", "alpha-Amylase + glucoamylase"])
        orgs = c.multiselect("Organisms", list(ORGANISMS), ["Saccharomyces cerevisiae", "Kluyveromyces marxianus", "Scheffersomyces stipitis",
                                                            "Pichia kudriavzevii", "Co-culture (S. cerevisiae + pentose yeast)"])
        a, b, c, e = st.columns(4)
        pre = a.selectbox("Pretreatment", list(PRETREATMENTS), index=1)
        mode = b.selectbox("Strategy", list(FERMENTATION_MODES), index=2)
        cond = c.radio("Temperature / pH", ["Each organism's optimum", "Fixed values"])
        detox = e.checkbox("Detoxified", True)
        if cond == "Fixed values":
            a, b, c = st.columns(3)
            Tf = a.slider("Temperature (°C)", 15.0, 70.0, 32.0); pHf = b.slider("pH", 2.5, 8.5, 5.0)
        tm = st.slider("Fermentation time (h)", 12.0, 200.0, 72.0, 6.0)
    n = len(subs) * len(enzs) * len(orgs)
    if n == 0:
        st.info("Select at least one item in each list."); return
    if n > 600:
        st.warning(f"{n} combinations selected — please reduce to ≤ 600."); return
    designs = []
    for s, en, o in itertools.product(subs, enzs, orgs):
        op = ORGANISMS[o]
        designs.append(dict(d, substrate=s, enzyme=en, organism=o, pretreatment=pre, mode=mode, detoxified=detox, time_h=tm,
                            sugar_gL=SUBSTRATES[s]["sugar_gL"], solids_pct=SUBSTRATES[s]["solids"],
                            enzyme_loading=ENZYMES[en]["fpu_default"] or (10.0 if en != "None" else 0.0),
                            temperature=op["T_opt"] if cond.startswith("Each") else Tf,
                            pH=op["pH_opt"] if cond.startswith("Each") else pHf))
    with st.spinner(f"Evaluating {n} combinations…"):
        results = predict_batch(designs)
    rows = []
    for x, r in zip(designs, results):
        crit = [t for l, t, _ in r["warnings"] if l == "critical" and "yield" not in t.lower()]
        warn = [t for l, t, _ in r["warnings"] if l == "warning" and "yield" not in t.lower()]
        rows.append(dict(Substrate=x["substrate"], Enzyme=x["enzyme"], Organism=x["organism"], T=x["temperature"], pH=x["pH"],
                         Titer_gL=round(r["titer"], 2), Class=r["klass"], Efficiency_pct=round(r["efficiency_pct"], 1),
                         Productivity=round(r["productivity"], 3), Critical=len(crit), Warnings=len(warn), Issues="; ".join(crit + warn)))
    res = pd.DataFrame(rows)
    # tie-breaks: fewer warnings first, then designs that do not add a redundant (costly) enzyme
    res["_redundant_enzyme"] = [int(e != "None" and SUBSTRATES[s]["polymer"] == "free sugar") for s, e in zip(res.Substrate, res.Enzyme)]
    res = res.sort_values(["Critical", "Titer_gL", "Warnings", "_redundant_enzyme"], ascending=[True, False, True, True]) \
        .drop(columns="_redundant_enzyme").reset_index(drop=True)
    best = res.iloc[0]
    c = st.columns(4)
    kpi(c[0], n, "combinations"); kpi(c[1], f"{best.Titer_gL:.1f} g/L", "best safe titer")
    kpi(c[2], (res.Class == "High").sum(), "high-yield designs"); kpi(c[3], (res.Critical > 0).sum(), "designs with critical risk")
    st.success(f"🏆 Recommended: **{best.Substrate}** + **{best.Enzyme}** + **{best.Organism}** at {best['T']:.0f} °C, pH {best.pH:.1f} "
               f"→ **{best.Titer_gL:.1f} g/L** ({best.Class}).")
    t1, t2, t3 = st.tabs(["Ranking table", "Heatmap", "Top 10"])
    with t1:
        st.dataframe(res, width="stretch", height=420,
                     column_config={"Titer_gL": st.column_config.ProgressColumn("Titer (g/L)", min_value=0, max_value=float(max(res.Titer_gL.max(), 1)), format="%.1f")})
        st.download_button("⬇️ Download ranking (CSV)", res.to_csv(index=False), "combination_ranking.csv")
    with t2:
        hm = res.groupby(["Organism", "Substrate"]).Titer_gL.max().unstack()
        fig = px.imshow(hm, color_continuous_scale="RdYlGn", aspect="auto", text_auto=".1f",
                        labels=dict(color="Best titer (g/L)"), title="Best titer for each organism × substrate (over selected enzymes)")
        fig.update_layout(height=120 + 45 * len(hm))
        st.plotly_chart(fig, width="stretch")
    with t3:
        top = res.head(10).copy(); top["Design"] = top.Substrate.str[:28] + " | " + top.Enzyme.str[:18] + " | " + top.Organism.str[:22]
        fig = px.bar(top[::-1], x="Titer_gL", y="Design", color="Class", color_discrete_map=CLASS_COLOR, orientation="h", text="Titer_gL")
        fig.update_layout(height=480)
        st.plotly_chart(fig, width="stretch")


def page_optimizer():
    st.title("🎯 Condition optimizer")
    st.caption("Grid search over temperature, pH and time for a fixed design. Finds the highest-titer, risk-free operating window.")
    with st.container(border=True):
        inp = input_panel("o")
    a, b = st.columns(2)
    o = ORGANISMS[inp["organism"]]
    Tr = a.slider("Temperature search range (°C)", 15.0, 70.0, (float(max(15, o["T_opt"] - 10)), float(min(70, o["T_max"] + 3))))
    pr = b.slider("pH search range", 2.5, 8.5, (3.5, 7.0))
    if st.button("🚀 Run optimisation", type="primary"):
        Ts, pHs = np.linspace(*Tr, 14), np.linspace(*pr, 12)
        times = [24, 48, 72, 96, 120]
        grid = [(float(t), float(T), float(p)) for t in times for T in Ts for p in pHs]
        with st.spinner(f"Searching {len(grid)} operating points…"):
            results = predict_batch([dict(inp, temperature=T, pH=p, time_h=t) for t, T, p in grid])
        g = pd.DataFrame([dict(T=T, pH=p, time=t, titer=r["titer"], productivity=r["productivity"],
                               crit=sum(l == "critical" and "yield" not in ti.lower() for l, ti, _ in r["warnings"]))
                          for (t, T, p), r in zip(grid, results)])
        safe = g[g.crit == 0] if (g.crit == 0).any() else g
        best = safe.sort_values(["titer", "productivity"], ascending=False).iloc[0]
        bp = safe.sort_values("productivity", ascending=False).iloc[0]
        c = st.columns(4)
        kpi(c[0], f"{best['T']:.1f} °C", "optimal temperature"); kpi(c[1], f"{best.pH:.2f}", "optimal pH")
        kpi(c[2], f"{best.time:.0f} h", "time"); kpi(c[3], f"{best.titer:.1f} g/L", "max titer")
        st.info(f"⚡ Highest productivity: {bp.productivity:.2f} g/L/h at {bp['T']:.1f} °C, pH {bp.pH:.2f}, {bp.time:.0f} h ({bp.titer:.1f} g/L).")
        sl = g[g.time == best.time].pivot_table(index="pH", columns="T", values="titer")
        fig = go.Figure(go.Contour(z=sl.values, x=sl.columns, y=sl.index, colorscale="RdYlGn", contours=dict(showlabels=True),
                                   colorbar=dict(title="g/L")))
        fig.add_trace(go.Scatter(x=[best["T"]], y=[best.pH], mode="markers", marker=dict(symbol="star", size=18, color="black"), name="optimum"))
        fig.update_layout(title=f"Response surface at {best.time:.0f} h", xaxis_title="Temperature (°C)", yaxis_title="pH", height=480)
        st.plotly_chart(fig, width="stretch")
        tt = g.groupby("time").titer.max().reset_index()
        st.plotly_chart(px.line(tt, x="time", y="titer", markers=True, title="Best achievable titer vs fermentation time",
                                labels={"time": "Time (h)", "titer": "Titer (g/L)"}), width="stretch")


def page_insights():
    st.title("📊 Data insights (EDA)")
    raw, clean, feats = data()
    d = clean[clean.ethanol_titer_gL.notna()]
    c = st.columns(4)
    kpi(c[0], f"{d.ethanol_titer_gL.median():.1f} g/L", "median titer"); kpi(c[1], f"{d.ethanol_titer_gL.max():.0f} g/L", "max titer")
    kpi(c[2], f"{clean.ethanol_yield_gg.mean():.2f} g/g", "mean yield"); kpi(c[3], f"{clean.temperature_C.median():.0f} °C", "median temperature")
    st.write("")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(d, x="ethanol_titer_gL", nbins=30, color_discrete_sequence=[GREEN], title="Ethanol titer distribution"), width="stretch")
    b.plotly_chart(px.pie(clean, names="substrate_category", hole=0.45, title="Substrate categories",
                          color_discrete_sequence=px.colors.sequential.Greens_r), width="stretch")
    by = st.selectbox("Compare titer by", ["organism", "substrate_category", "fermentation_mode", "pretreatment_class", "enzyme_group"])
    order = d.groupby(by).ethanol_titer_gL.median().sort_values(ascending=False).index
    fig = px.box(d, x=by, y="ethanol_titer_gL", points="all", category_orders={by: list(order)}, color_discrete_sequence=[GREEN])
    fig.update_layout(height=470, xaxis_tickangle=-30)
    st.plotly_chart(fig, width="stretch")
    xcol = st.selectbox("Scatter: x-axis", ["temperature_C", "pH", "time_h", "initial_sugar_gL", "solids_loading_pct", "enzyme_loading_FPU_g"])
    st.plotly_chart(px.scatter(d, x=xcol, y="ethanol_titer_gL", color="substrate_category", hover_data=["substrate_name", "organism"],
                               title=f"Ethanol titer vs {xcol}"), width="stretch")
    st.subheader("Report figures")
    figs = sorted(FIGURES.glob("*.png"))
    sel = st.selectbox("Figure", [f.name for f in figs])
    st.image(str(FIGURES / sel), width="stretch")


def page_models():
    st.title("🧠 Model performance")
    _, _, _, m = artifacts()
    reg = pd.read_csv(MODELS / "regression_comparison.csv")
    clf = pd.read_csv(MODELS / "classification_comparison.csv")
    c = st.columns(4)
    kpi(c[0], m["best_regressor"].split(" (")[0], "best regressor"); kpi(c[1], f"{m['best_regressor_test']['R2']:.2f}", "test R²")
    kpi(c[2], f"{m['best_regressor_test']['MAE']:.1f} g/L", "test MAE"); kpi(c[3], f"{m['classification_report']['accuracy']:.0%}", "class accuracy")
    st.markdown(f"""
**Validation protocol.** {m['n_records']} experiments → stratified 80/20 split ({m['n_train']} train / {m['n_test']} test).
Model selection uses **repeated 5-fold CV (3 × 5 = 15 fits)** on the training set. A stricter **leave-paper-out GroupKFold**
checks how well the model generalises to *studies it has never seen*. The target is modelled as log(1 + titer).
""")
    st.subheader("Regression models")
    st.dataframe(reg.style.format(precision=3).highlight_max(subset=["CV_R2", "Test_R2"], color="#cdebd9"), width="stretch")
    a, b = st.columns(2)
    a.image(str(FIGURES / "14_actual_vs_predicted.png"), width="stretch")
    b.image(str(FIGURES / "16_feature_importance.png"), width="stretch")
    st.subheader("Yield-class classifiers")
    st.dataframe(clf.style.format(precision=3).highlight_max(subset=["CV_F1_macro", "Test_Accuracy"], color="#cdebd9"), width="stretch")
    a, b = st.columns(2)
    a.image(str(FIGURES / "17_confusion_matrix.png"), width="stretch")
    rep = pd.DataFrame(m["classification_report"]).T.drop(columns="support", errors="ignore")
    b.dataframe(rep.style.format(precision=3), width="stretch")


def page_knowledge():
    st.title("📚 Bioprocess knowledge base")
    t1, t2, t3, t4 = st.tabs(["Organisms", "Enzymes", "Substrates", "Pretreatments"])
    with t1:
        df = pd.DataFrame(ORGANISMS).T.rename_axis("Organism").reset_index()
        st.dataframe(df, width="stretch", height=520)
        sel = st.multiselect("Compare temperature response", list(ORGANISMS), ["Saccharomyces cerevisiae", "Kluyveromyces marxianus", "Scheffersomyces stipitis"])
        T = np.linspace(10, 70, 200)
        fig = go.Figure([go.Scatter(x=T, y=[ctmi(t, ORGANISMS[o]["T_min"], ORGANISMS[o]["T_opt"], ORGANISMS[o]["T_max"]) for t in T], name=o) for o in sel])
        fig.update_layout(xaxis_title="Temperature (°C)", yaxis_title="Relative activity", height=380)
        st.plotly_chart(fig, width="stretch")
    with t2:
        st.dataframe(pd.DataFrame(ENZYMES).T.rename_axis("Enzyme").reset_index(), width="stretch")
    with t3:
        st.dataframe(pd.DataFrame(SUBSTRATES).T.rename_axis("Substrate").reset_index(), width="stretch", height=520)
    with t4:
        st.dataframe(pd.DataFrame(PRETREATMENTS).T.rename_axis("Pretreatment").reset_index(), width="stretch")


def page_data():
    st.title("🗂️ Datasets")
    raw, clean, feats = data()
    st.info("The **original dataset is never modified**. Cleaning writes a new file (`bioethanol_clean.csv`) and feature "
            "engineering writes the model-ready training set (`bioethanol_model_ready.csv`).")
    pp = papers()
    m1, m2, m3 = st.columns(3)
    m1.metric("Research papers", len(pp))
    m2.metric("Experiments in dataset", int(pp["Experiments"].sum()))
    m3.metric("Experiments used for training", feats.shape[0])
    t1, t2, t3, t4 = st.tabs([f"Raw ({raw.shape[0]}×{raw.shape[1]})", f"Cleaned ({clean.shape[0]}×{clean.shape[1]})",
                              f"Model-ready ({feats.shape[0]}×{feats.shape[1]})", f"Research papers ({len(pp)})"])
    t1.dataframe(raw, width="stretch", height=480)
    with t2:
        st.dataframe(clean, width="stretch", height=480)
        st.download_button("⬇️ Download cleaned dataset", clean.to_csv(index=False), "bioethanol_clean.csv")
    with t3:
        st.dataframe(feats, width="stretch", height=480)
        st.download_button("⬇️ Download model-ready dataset", feats.to_csv(index=False), "bioethanol_model_ready.csv")
    with t4:
        st.caption("Every source paper in the dataset, with the number of experiments taken from it. Click a link to open the paper.")
        st.dataframe(pp, width="stretch", height=480, hide_index=True,
                     column_config={"Paper link": st.column_config.LinkColumn("Paper link")})
        st.download_button("⬇️ Download paper list", pp.to_csv(index=False), "research_papers.csv")


def page_about():
    st.title("ℹ️ About the project")
    _, _, _, m = artifacts()
    st.markdown(f"""
**Title:** AI-based prediction of bioethanol yield from sugarcane and other agro-industrial substrates using
Saccharomyces and non-Saccharomyces organisms.

**Pipeline:** raw literature data → regex-based cleaning & unit harmonisation → domain-aware imputation →
45 model features → 9 regression (incl. voting ensemble) + 6 classification algorithms → hybrid knowledge-guided predictor → Streamlit.

**Why hybrid?** Published experiments are almost always run near optimal conditions, so a purely data-driven model has
seen very few failed fermentations. Cardinal temperature/pH models, enzyme–substrate rules and stoichiometric limits
let the system respond correctly to conditions outside that window.

**Limitations:** {m['n_records']} labelled experiments from {m['n_papers']} heterogeneous studies; several parameters (pH, time, sugar) were
frequently not reported and were imputed. Predictions are decision support for experiment planning, not a
substitute for laboratory validation.

**Tech stack:** Python · pandas · scikit-learn · XGBoost · Plotly · Matplotlib/Seaborn · Streamlit.
""")


pages = st.navigation([
    st.Page(page_home, title="Home", icon="🏠", default=True),
    st.Page(page_predict, title="Predict yield", icon="🔬", url_path="predict"),
    st.Page(page_explorer, title="Combination explorer", icon="⚗️", url_path="explorer"),
    st.Page(page_optimizer, title="Optimizer", icon="🎯", url_path="optimizer"),
    st.Page(page_insights, title="Data insights", icon="📊", url_path="insights"),
    st.Page(page_models, title="Model performance", icon="🧠", url_path="models"),
    st.Page(page_knowledge, title="Knowledge base", icon="📚", url_path="knowledge"),
    st.Page(page_data, title="Datasets", icon="🗂️", url_path="datasets"),
    st.Page(page_about, title="About", icon="ℹ️", url_path="about"),
])
with st.sidebar:
    st.markdown("### 🌿 BioEthanol AI")
    st.caption("Bioethanol yield prediction system · Minor project")
    st.markdown(f"📚 **{len(papers())} research papers** · {int(papers()['Experiments'].sum())} experiments")
pages.run()
