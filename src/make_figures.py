"""
Step 4 - Publication-quality figures (300 dpi PNG) for the report and the presentation.
Output: reports/figures/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

from .config import CLEAN_CSV, FEATURES_CSV, FIGURES, METRICS_JSON, MODELS, RAW_XLSX
from .knowledge_base import ORGANISMS, THEORETICAL_YIELD, ctmi

PRIMARY, ACCENT, GOOD, BAD = "#1b6b4f", "#e08a1e", "#2e8b57", "#c0392b"
PALETTE = ["#1b6b4f", "#2f9e7a", "#7cc4a4", "#e08a1e", "#f2b766", "#5b7fa6", "#9fb4cc", "#a65b5b", "#c79a9a", "#6d6d6d"]
CLASS_COLORS = {"Low": "#c0392b", "Medium": "#e08a1e", "High": "#2e8b57"}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.family": "DejaVu Sans", "font.size": 10.5,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved", name)


def short(org):
    rep = {"Saccharomyces cerevisiae": "S. cerevisiae", "Kluyveromyces marxianus": "K. marxianus",
           "Scheffersomyces": "S.", "Pichia kudriavzevii": "P. kudriavzevii", "Co-culture": "Co-cult.",
           "Wickerhamomyces anomalus": "W. anomalus", "Candida tropicalis": "C. tropicalis",
           "Other non-Saccharomyces yeast": "Other non-Sacch. yeast", "(engineered)": "(eng.)"}
    for k, v in rep.items():
        org = org.replace(k, v)
    return org


def run():
    raw = pd.read_excel(RAW_XLSX).iloc[:172]
    clean = pd.read_csv(CLEAN_CSV)
    feat = pd.read_csv(FEATURES_CSV)
    m = json.loads(METRICS_JSON.read_text())
    reg = pd.DataFrame(m["regression_table"])
    clf = pd.DataFrame(m["classification_table"])
    d = clean[clean.ethanol_titer_gL.notna()].copy()
    d["org_short"] = d["organism"].fillna("NR").map(short)

    # 01 missing / not-reported values in the RAW data
    cols = [c for c in raw.columns if c != "Research paper link"]
    miss = raw[cols].apply(lambda s: s.isna() | s.astype(str).str.strip().str.upper().isin(["NR", "UC", "NAN"])).mean() * 100
    miss = miss.sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(miss.index, miss.values, color=[BAD if v > 50 else ACCENT if v > 20 else PRIMARY for v in miss.values])
    for i, v in enumerate(miss.values):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlabel("% of records missing / 'Not Reported'"); ax.set_xlim(0, 105)
    ax.set_title("Data completeness of the raw literature dataset")
    save(fig, "01_missing_values_raw.png")

    # 02 target distribution
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(d.ethanol_titer_gL, bins=25, color=PRIMARY, kde=True, ax=axs[0])
    axs[0].axvline(10, color=BAD, ls="--", lw=1.2); axs[0].axvline(40, color=GOOD, ls="--", lw=1.2)
    axs[0].text(11, axs[0].get_ylim()[1] * 0.9, "10 g/L", color=BAD); axs[0].text(41, axs[0].get_ylim()[1] * 0.9, "40 g/L", color=GOOD)
    axs[0].set(title="Ethanol titer distribution", xlabel="Ethanol titer (g/L)", ylabel="Number of experiments")
    sns.histplot(np.log1p(d.ethanol_titer_gL), bins=20, color=ACCENT, kde=True, ax=axs[1])
    axs[1].set(title="After log(1 + x) transform", xlabel="log(1 + titer)", ylabel="")
    save(fig, "02_titer_distribution.png")

    # 03 organisms
    vc = clean["organism"].fillna("Not reported").map(short).value_counts()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(vc.index[::-1], vc.values[::-1], color=PRIMARY)
    for i, v in enumerate(vc.values[::-1]):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9)
    ax.set(title="Fermenting organisms in the dataset", xlabel="Number of experiments")
    save(fig, "03_organism_counts.png")

    # 04 substrate categories (donut)
    vc = clean.substrate_category.value_counts()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    w, *_ = ax.pie(vc.values, labels=None, colors=PALETTE[:len(vc)], startangle=90, wedgeprops=dict(width=0.42, edgecolor="white"),
                   autopct=lambda p: f"{p:.0f}%" if p > 3 else "", pctdistance=0.79)
    ax.legend(w, [f"{k} ({v})" for k, v in vc.items()], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title("Substrate categories"); ax.axis("equal")
    save(fig, "04_substrate_categories.png")

    # 05 titer by organism (>=3 records)
    keep = d.org_short.value_counts()[lambda s: s >= 3].index
    order = d[d.org_short.isin(keep)].groupby("org_short").ethanol_titer_gL.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(data=d[d.org_short.isin(keep)], y="org_short", x="ethanol_titer_gL", order=order, color="#cfe8dd", ax=ax, fliersize=0)
    sns.stripplot(data=d[d.org_short.isin(keep)], y="org_short", x="ethanol_titer_gL", order=order, color=PRIMARY, size=4, alpha=0.7, ax=ax)
    ax.set(title="Ethanol titer by organism (organisms with ≥3 experiments)", xlabel="Ethanol titer (g/L)", ylabel="")
    save(fig, "05_titer_by_organism.png")

    # 06 titer by substrate category
    order = d.groupby("substrate_category").ethanol_titer_gL.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.boxplot(data=d, x="substrate_category", y="ethanol_titer_gL", order=order, palette=PALETTE, ax=ax, fliersize=0)
    sns.stripplot(data=d, x="substrate_category", y="ethanol_titer_gL", order=order, color="black", size=3, alpha=0.5, ax=ax)
    ax.set(title="Ethanol titer by substrate category", xlabel="", ylabel="Ethanol titer (g/L)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, "06_titer_by_substrate.png")

    # 07 titer by fermentation mode
    order = d.groupby("fermentation_mode").ethanol_titer_gL.median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.boxplot(data=d, x="fermentation_mode", y="ethanol_titer_gL", order=order, palette=PALETTE, ax=ax, fliersize=0)
    sns.stripplot(data=d, x="fermentation_mode", y="ethanol_titer_gL", order=order, color="black", size=3, alpha=0.5, ax=ax)
    ax.set(title="Ethanol titer by fermentation strategy", xlabel="", ylabel="Ethanol titer (g/L)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, "07_titer_by_fermentation_mode.png")

    # 08 temperature / pH / time scatter
    grp = d["organism"].fillna("Other non-Saccharomyces yeast").map(lambda o: ORGANISMS.get(o, {"group": "Other"})["group"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, lab in zip(axs, ["temperature_C", "pH", "time_h"], ["Temperature (°C)", "pH", "Fermentation time (h)"]):
        sns.scatterplot(x=d[col], y=d.ethanol_titer_gL, hue=grp, palette=PALETTE[:5], ax=ax, s=45, alpha=0.8, edgecolor="white")
        ax.set(xlabel=lab, ylabel="Ethanol titer (g/L)", title=f"Titer vs {lab.split(' (')[0].lower()}")
        if ax is not axs[0]:
            ax.get_legend().remove()
    axs[0].legend(title="Organism group", fontsize=8, title_fontsize=9)
    save(fig, "08_process_parameters_vs_titer.png")

    # 09 sugar vs titer with stoichiometric limit
    s = d[d.initial_sugar_gL.notna()]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    xs = np.linspace(0, s.initial_sugar_gL.max() * 1.05, 50)
    ax.plot(xs, THEORETICAL_YIELD * xs, color=BAD, ls="--", label="Theoretical max (0.511 g/g)")
    ax.plot(xs, 0.9 * THEORETICAL_YIELD * xs, color=ACCENT, ls=":", label="90% of theoretical")
    ax.scatter(s.initial_sugar_gL, s.ethanol_titer_gL, c=PRIMARY, s=45, alpha=0.8, edgecolor="white", label="Reported experiments")
    ax.set(xlabel="Initial fermentable sugar (g/L)", ylabel="Ethanol titer (g/L)", title="Sugar availability vs ethanol titer")
    ax.legend()
    save(fig, "09_sugar_vs_titer.png")

    # 10 correlation heatmap (engineered numeric features)
    cols = ["temperature_C", "pH", "time_h", "initial_sugar_gL", "solids_loading_pct", "enzyme_loading_FPU_g", "abs_temp_dev",
            "f_temperature", "xylose_fermenter", "org_ethanol_tolerance", "inhibitor_risk", "theoretical_max_titer",
            "is_ssf_like", "detoxified", "ethanol_titer_gL"]
    corr = feat[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(corr, cmap="RdYlGn", center=0, annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax)
    ax.set_title("Correlation matrix of engineered features")
    save(fig, "10_correlation_heatmap.png")

    # 11 pretreatment and enzyme
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in zip(axs, ["pretreatment_class", "enzyme_group"], ["Pretreatment method", "Hydrolytic enzyme group"]):
        g = d.groupby(col).ethanol_titer_gL.agg(["median", "count"]).sort_values("median")
        ax.barh(g.index, g["median"], color=PRIMARY if col == "pretreatment_class" else ACCENT)
        for i, (v, n) in enumerate(zip(g["median"], g["count"])):
            ax.text(v + 0.5, i, f"{v:.1f} (n={n})", va="center", fontsize=8.5)
        ax.set(title=f"Median titer by {title.lower()}", xlabel="Median ethanol titer (g/L)")
    save(fig, "11_pretreatment_enzyme_effect.png")

    # 12 class distribution
    vc = feat.titer_class.value_counts().reindex(["Low", "Medium", "High"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(vc.index, vc.values, color=[CLASS_COLORS[k] for k in vc.index])
    for i, v in enumerate(vc.values):
        ax.text(i, v + 1, str(v), ha="center", fontweight="bold")
    ax.set(title="Yield classes (Low <10, Medium 10–40, High ≥40 g/L)", ylabel="Experiments")
    save(fig, "12_yield_class_distribution.png")

    # 13 regression model comparison
    r = reg.sort_values("CV_R2")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(r)); h = 0.27
    ax.barh(y + h, r.CV_R2, h, color=PRIMARY, label="5-fold CV R² (train)")
    ax.barh(y, r.Test_R2, h, color=ACCENT, label="Hold-out test R²")
    ax.barh(y - h, r.GroupCV_R2, h, color="#5b7fa6", label="Leave-paper-out CV R²")
    ax.set_yticks(y); ax.set_yticklabels(r.Model); ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="R²", title="Regression model comparison"); ax.legend(loc="lower right", fontsize=9)
    save(fig, "13_regression_model_comparison.png")

    # 14 actual vs predicted (hold-out test) + OOF
    tp = pd.read_csv(MODELS / "test_predictions.csv")
    oof = pd.read_csv(MODELS / "oof_predictions.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, df_, a, p, title in [(axs[0], tp, "actual_gL", "predicted_gL", f"Hold-out test set — {m['best_regressor']}"),
                                 (axs[1], oof, "actual_gL", "oof_pred_gL", "Out-of-fold predictions (all data)")]:
        lim = max(df_[a].max(), df_[p].max()) * 1.05
        ax.plot([0, lim], [0, lim], color=BAD, ls="--", lw=1.2, label="Ideal (y = x)")
        ax.scatter(df_[a], df_[p], color=PRIMARY, s=50, alpha=0.75, edgecolor="white")
        from sklearn.metrics import r2_score, mean_absolute_error
        ax.text(0.04, 0.92, f"R² = {r2_score(df_[a], df_[p]):.3f}\nMAE = {mean_absolute_error(df_[a], df_[p]):.2f} g/L",
                transform=ax.transAxes, fontsize=10.5, va="top", bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Actual titer (g/L)", ylabel="Predicted titer (g/L)", title=title)
        ax.legend(loc="lower right")
    save(fig, "14_actual_vs_predicted.png")

    # 15 residuals
    res = tp.predicted_gL - tp.actual_gL
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    axs[0].scatter(tp.predicted_gL, res, color=PRIMARY, alpha=0.8, edgecolor="white", s=50); axs[0].axhline(0, color=BAD, ls="--")
    axs[0].set(xlabel="Predicted titer (g/L)", ylabel="Residual (pred − actual)", title="Residuals vs predicted")
    sns.histplot(res, kde=True, color=ACCENT, ax=axs[1]); axs[1].set(title="Residual distribution", xlabel="Residual (g/L)")
    save(fig, "15_residual_analysis.png")

    # 16 feature importance
    imp = pd.read_csv(MODELS / "feature_importance.csv").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=PRIMARY, ecolor="#888888", capsize=3)
    ax.set(title="Top 15 features (permutation importance on test set)", xlabel="Mean decrease in R²")
    save(fig, "16_feature_importance.png")

    # 17 confusion matrix
    cm = np.array(m["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=m["class_order"], yticklabels=m["class_order"],
                cbar=False, annot_kws={"size": 16, "weight": "bold"}, ax=ax)
    ax.set(xlabel="Predicted class", ylabel="Actual class", title=f"Confusion matrix — {m['best_classifier']}")
    save(fig, "17_confusion_matrix.png")

    # 18 classifier comparison
    c = clf.sort_values("CV_F1_macro")
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(c)); h = 0.38
    ax.barh(y + h / 2, c.CV_F1_macro, h, color=PRIMARY, label="CV macro-F1")
    ax.barh(y - h / 2, c.Test_Accuracy, h, color=ACCENT, label="Test accuracy")
    ax.set_yticks(y); ax.set_yticklabels(c.Model); ax.set_xlim(0, 1)
    ax.set(title="Yield-class classifier comparison", xlabel="Score"); ax.legend(loc="lower right")
    save(fig, "18_classifier_comparison.png")

    # 19 temperature response (cardinal model) per organism
    fig, ax = plt.subplots(figsize=(10, 5.5))
    T = np.linspace(10, 70, 300)
    for i, org in enumerate(["Saccharomyces cerevisiae", "Kluyveromyces marxianus", "Scheffersomyces stipitis", "Pichia kudriavzevii",
                             "Zymomonas mobilis", "Clostridium thermocellum"]):
        p = ORGANISMS[org]
        ax.plot(T, [ctmi(t, p["T_min"], p["T_opt"], p["T_max"]) for t in T], lw=2.2, color=PALETTE[[0, 3, 5, 1, 7, 9][i]], label=short(org))
    ax.axvspan(45, 55, color="#f2b766", alpha=0.25); ax.text(46, 1.03, "cellulase optimum", fontsize=9)
    ax.set(xlabel="Temperature (°C)", ylabel="Relative activity (0–1)", title="Cardinal temperature model (CTMI) used for warnings", ylim=(0, 1.1))
    ax.legend(ncol=2, fontsize=9)
    save(fig, "19_temperature_response_curves.png")

    # 20 yield efficiency by organism
    e = clean[clean.theoretical_efficiency_pct.notna()].copy(); e["org_short"] = e.organism.fillna("NR").map(short)
    keep = e.org_short.value_counts()[lambda s: s >= 3].index
    g = e[e.org_short.isin(keep)].groupby("org_short").theoretical_efficiency_pct.mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(g.index, g.values, color=[GOOD if v >= 75 else ACCENT if v >= 55 else BAD for v in g.values])
    for i, v in enumerate(g.values):
        ax.text(v + 1, i, f"{v:.0f}%", va="center")
    ax.set(xlim=(0, 105), xlabel="Mean % of theoretical yield", title="Fermentation efficiency by organism")
    save(fig, "20_efficiency_by_organism.png")

    # 21 pipeline flowchart
    fig, ax = plt.subplots(figsize=(14, 3.3)); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0.9, 4)
    steps = [("Raw literature\ndataset", f"{len(clean)} experiments × 22\ntext columns ({clean.paper_id.nunique()} papers)"),
             ("Data cleaning", "Regex parsing, unit\nconversion, ontology"),
             ("Imputation", "Domain-aware\n(organism optima)"),
             ("Feature\nengineering", "45 features: CTMI,\ninhibitor risk, caps"),
             ("ML training", "9 regressors +\n6 classifiers, CV"),
             ("Hybrid predictor", "ML × bioprocess\ncorrection + cap"),
             ("Streamlit app", "Prediction, warnings,\noptimizer, explorer")]
    for i, (t, sub) in enumerate(steps):
        x = 0.2 + i * 1.97
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.7, 1.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc=PRIMARY if i % 2 == 0 else "#2f9e7a", ec="none"))
        ax.text(x + 0.85, 2.55, t, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
        ax.text(x + 0.85, 1.65, sub, ha="center", va="center", color="#eafff5", fontsize=8.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.95, 2.15), xytext=(x + 1.76, 2.15), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2))
    ax.text(7, 3.65, "End-to-end methodology of the Bioethanol Yield Prediction System", ha="center", fontsize=14, fontweight="bold")
    save(fig, "21_methodology_pipeline.png")

    # 22 hybrid prediction architecture
    fig, ax = plt.subplots(figsize=(12, 5)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 5)
    def box(x, y, w, h, txt, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6))
    box(0.1, 1.8, 2.5, 1.4, "User inputs\nsubstrate · enzyme\norganism · T · pH\ntime · sugar", "#5b7fa6")
    box(3.0, 3.3, 2.4, 1.1, "FeatureBuilder\n(same as training)", PRIMARY)
    box(3.0, 0.6, 2.4, 1.1, "Knowledge base\ncardinal T/pH, enzymes", "#a65b5b")
    box(6.0, 3.3, 2.3, 1.1, m["best_regressor"].replace(" (", "\n(") + f"\n+ {m['best_classifier']} classifier", PRIMARY)
    box(6.0, 0.6, 2.3, 1.1, "Correction factors\n+ physical cap", "#a65b5b")
    box(9.0, 3.3, 2.7, 1.1, "Predicted titer, yield,\nefficiency, interval", ACCENT)
    box(9.0, 0.6, 2.7, 1.1, "Risk engine\ncritical / warning / info", "#c0392b")
    arrow((2.4, 2.7), (3.0, 3.8)); arrow((2.4, 2.3), (3.0, 1.2)); arrow((5.4, 3.85), (6.0, 3.85)); arrow((5.4, 1.15), (6.0, 1.15))
    arrow((8.3, 3.85), (9.0, 3.85)); arrow((8.3, 1.15), (9.0, 1.15)); arrow((7.15, 1.7), (7.15, 3.3)); arrow((8.3, 1.4), (9.0, 3.4))
    ax.text(6, 4.75, "Hybrid (knowledge-guided) prediction architecture", ha="center", fontsize=14, fontweight="bold")
    save(fig, "22_hybrid_architecture.png")
    print(f"[figures] saved to {FIGURES}")


if __name__ == "__main__":
    run()
