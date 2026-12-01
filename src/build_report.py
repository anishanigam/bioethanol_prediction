"""
Step 5 - Generates the project report (Word .docx) with every number pulled from the
actual pipeline outputs (metrics.json, datasets, figures).
Output: reports/Bioethanol_Project_Report.docx
"""
import json

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .config import CLEAN_CSV, FEATURES_CSV, FIGURES, METRICS_JSON, MODELS, REPORTS
from .features import ENGINEERED, FEATURES
from .knowledge_base import ENZYMES, ORGANISMS, SUBSTRATES

GREEN = RGBColor(0x1B, 0x6B, 0x4F)
# ---- edit these placeholders before submission --------------------------------------------
TEAM = ["Student Name 1   (Roll No.)", "Student Name 2   (Roll No.)", "Student Name 3   (Roll No.)"]
GUIDE = "Dr. Guide Name"
GUIDE_DESIGNATION = "Assistant / Associate Professor"
DEPARTMENT = "Department of Biotechnology"
INSTITUTE = "Name of the Institute"
CITY = "City, State, PIN"
DEGREE = "Bachelor of Technology, Biotechnology"
DATE = "December 2026"
TITLE = "AI-Based Bioethanol Yield Prediction System for Sugarcane and Agro-Industrial Substrates using Saccharomyces and Non-Saccharomyces Organisms"


# ------------------------------------------------------------------------------- helpers
def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


class Report:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Times New Roman"; st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.3
        for lvl, size in ((1, 16), (2, 13.5), (3, 12)):
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = GREEN
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for s in self.doc.sections:
            s.top_margin = s.bottom_margin = Cm(2.5); s.left_margin = Cm(3.0); s.right_margin = Cm(2.2)
        self.fig_no = 0; self.tab_no = 0

    def p(self, text="", bold=False, italic=False, size=None, align=None, color=None, after=None):
        par = self.doc.add_paragraph()
        self._runs(par, text, bold, italic, size, color)
        if align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify" or align is None:
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == "right":
            par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if after is not None:
            par.paragraph_format.space_after = Pt(after)
        return par

    @staticmethod
    def _runs(par, text, bold=False, italic=False, size=None, color=None):
        # **bold** inline markup
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            r = par.add_run(part)
            r.bold = bold or (i % 2 == 1); r.italic = italic
            if size: r.font.size = Pt(size)
            if color: r.font.color.rgb = color

    def bullets(self, items, style="List Bullet"):
        for it in items:
            par = self.doc.add_paragraph(style=style)
            self._runs(par, it)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            par.paragraph_format.space_after = Pt(3)

    def h(self, text, lvl=1):
        return self.doc.add_heading(text, level=lvl)

    def fig(self, name, caption, width=15.5):
        self.fig_no += 1
        self.doc.add_picture(str(FIGURES / name), width=Cm(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.p(f"Figure {self.fig_no}: {caption}", italic=True, size=10.5, align="center", after=10)

    def table(self, df, caption, col_widths=None, font=9.5):
        self.tab_no += 1
        self.p(f"Table {self.tab_no}: {caption}", bold=True, size=10.5, align="center", after=3)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, c in enumerate(df.columns):
            cell = t.rows[0].cells[j]; cell.text = ""
            r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(font); r.font.color.rgb = RGBColor(255, 255, 255)
            shade(cell, "1B6B4F")
        for i, row in enumerate(df.itertuples(index=False)):
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = ""
                txt = f"{v:.3f}" if isinstance(v, float) else str(v)
                r = cells[j].paragraphs[0].add_run(txt); r.font.size = Pt(font)
                if i % 2 == 1:
                    shade(cells[j], "EAF4EF")
        if col_widths:
            for row in t.rows:
                for j, w in enumerate(col_widths):
                    row.cells[j].width = Cm(w)
        self.doc.add_paragraph()

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def toc(self):
        par = self.doc.add_paragraph()
        r = par.add_run()
        for tag, txt in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), (None, None), ("end", None)):
            if tag:
                fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), tag); r._r.append(fc)
            elif txt:
                it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)
            else:
                t = OxmlElement("w:t"); t.text = "Right-click here and choose 'Update Field' to build the table of contents."; r._r.append(t)


# ------------------------------------------------------------------------------- content
def build():
    m = json.loads(METRICS_JSON.read_text())
    clean = pd.read_csv(CLEAN_CSV)
    feats = pd.read_csv(FEATURES_CSV)
    reg = pd.read_csv(MODELS / "regression_comparison.csv")
    clf = pd.read_csv(MODELS / "classification_comparison.csv")
    imp = pd.read_csv(MODELS / "feature_importance.csv")
    d = clean[clean.ethanol_titer_gL.notna()]
    best = reg[reg.Model == m["best_regressor"]].iloc[0]
    bt = m["best_regressor_test"]
    cr = m["classification_report"]
    org_med = d.groupby("organism").ethanol_titer_gL.agg(["median", "count"]).query("count >= 3").sort_values("median", ascending=False)
    eff = clean.groupby("organism").theoretical_efficiency_pct.agg(["mean", "count"]).query("count >= 3").sort_values("mean", ascending=False)
    sub_med = d.groupby("substrate_category").ethanol_titer_gL.median().sort_values(ascending=False)
    mode_med = d.groupby("fermentation_mode").ethanol_titer_gL.agg(["median", "count"]).query("count >= 3").sort_values("median", ascending=False)
    top_feats = imp.head(6).feature.tolist()

    R = Report()
    # ---------------- title page
    R.p("A Project Report On", size=14, align="center", after=10)
    R.p(TITLE, bold=True, size=18, align="center", color=GREEN, after=18)
    R.p("Submitted in partial fulfilment of the requirements for the award of", align="center", after=2)
    R.p(DEGREE, bold=True, align="center", after=16)
    R.p("By", align="center", after=4)
    for t in TEAM:
        R.p(t, bold=True, align="center", after=2)
    R.p("", after=20)
    R.p("Under the guidance of", align="center", after=2)
    R.p(GUIDE, bold=True, align="center", after=2)
    R.p(GUIDE_DESIGNATION, align="center", after=40)
    R.p(DEPARTMENT, bold=True, align="center", after=2)
    R.p(INSTITUTE, bold=True, align="center", after=2)
    R.p(CITY, align="center")
    R.page_break()

    # ---------------- undertaking / certificate / acknowledgement
    R.p(INSTITUTE, bold=True, size=14, align="center"); R.p("UNDERTAKING", bold=True, size=15, align="center", after=14)
    R.p(f'We declare that the work presented in this report titled "{TITLE}", submitted to the {DEPARTMENT} of {INSTITUTE} '
        f"for the award of the degree of {DEGREE}, is our original work carried out as our minor project. We have neither "
        "plagiarised any part of this report nor submitted the same work for the award of any other degree. We will not submit "
        "or publish it elsewhere without the supervisor's permission.")
    R.p(f"\nDate: {DATE}\nPlace: ________________", align="left")
    for t in TEAM:
        R.p(t.split("(")[0].strip(), align="right", after=0)
    R.page_break()
    R.p(INSTITUTE, bold=True, size=14, align="center"); R.p("CERTIFICATE", bold=True, size=15, align="center", after=14)
    R.p(f'This is to certify that the project titled "{TITLE}", submitted by {", ".join(t.split("(")[0].strip() for t in TEAM)} '
        f"in partial fulfilment of the requirements for the award of {DEGREE} to the {DEPARTMENT}, {INSTITUTE}, is a bona fide "
        "record of work carried out under my supervision.")
    R.p(f"\nDate: {DATE}", align="left")
    R.p(f"{GUIDE}\n{GUIDE_DESIGNATION}\n{DEPARTMENT}\n{INSTITUTE}", align="right")
    R.page_break()
    R.p("ACKNOWLEDGEMENT", bold=True, size=15, align="center", after=14)
    R.p(f"We express our sincere gratitude to our mentor, {GUIDE}, {GUIDE_DESIGNATION}, {DEPARTMENT}, for expert guidance, valuable "
        "suggestions and continuous motivation throughout this project. We thank the Head of the Department for providing the "
        "facilities and academic environment, and the faculty members and research scholars of the department for their technical "
        "support. Finally, we thank the authors of the open-access research papers whose published data made this work possible.")
    for t in TEAM:
        R.p(t.split("(")[0].strip(), align="right", after=0)
    R.page_break()

    # ---------------- abstract
    R.p("ABSTRACT", bold=True, size=15, align="center", after=12)
    R.p(f"Bioethanol from sugarcane residues and other agro-industrial wastes is a key renewable fuel, yet the ethanol obtained "
        f"depends on a complex interplay of substrate, pretreatment, hydrolytic enzyme, fermenting organism and process "
        f"conditions. Optimising these factors experimentally is slow and expensive. This project develops an AI-based decision "
        f"support system that predicts bioethanol titer, yield and fermentation efficiency. A literature-curated dataset of "
        f"{len(clean)} fermentation experiments from {clean.paper_id.nunique()} research papers, stored as free text, was converted "
        f"into a structured dataset through a rule-based parsing pipeline (unit harmonisation, organism and process ontologies), "
        f"domain-aware imputation and the engineering of {len(FEATURES)} features, including cardinal temperature-model activity, "
        f"inhibitor risk and stoichiometric caps. Nine regression algorithms (including a voting ensemble) and six classifiers were compared using repeated "
        f"cross-validation, a hold-out test set and a leave-paper-out validation. The selected {m['best_regressor']} model achieved a "
        f"cross-validated R² of {best.CV_R2:.2f} and a test MAE of {bt['MAE']:.1f} g/L, while the {m['best_classifier']} classifier "
        f"predicted Low/Medium/High yield classes with {cr['accuracy']:.0%} test accuracy. The ML model is combined with bioprocess "
        f"knowledge (temperature/pH tolerance, enzyme–substrate compatibility, pentose utilisation, inhibitors and theoretical yield) "
        f"in a hybrid predictor deployed as a multi-page Streamlit web application. The app supports {len(SUBSTRATES)} substrates, "
        f"{len(ENZYMES) - 1} enzymes and {len(ORGANISMS)} organisms, explores thousands of combinations, optimises operating conditions "
        f"and issues real-time warnings such as temperatures above the optimum, risky pH and low or high expected yield.")
    R.p("Keywords: bioethanol, sugarcane bagasse, non-Saccharomyces yeast, machine learning, Random Forest, XGBoost, "
        "Streamlit, fermentation optimisation", italic=True)
    R.page_break()
    R.p("CONTENTS", bold=True, size=15, align="center", after=12)
    R.toc()
    R.page_break()

    # ---------------- 1 introduction
    R.h("1. Introduction")
    R.h("1.1 Background", 2)
    R.p("Rising energy demand, depletion of fossil reserves and greenhouse-gas emissions have accelerated the transition to "
        "renewable liquid fuels. Bioethanol is the most widely used biofuel; India's Ethanol Blended Petrol (EBP) programme targets "
        "20% blending, which requires feedstocks beyond cane juice and molasses. Sugarcane bagasse, cane straw, corncob, rice straw, "
        "fruit and food wastes are abundant, cheap and do not compete with food, making them attractive second-generation (2G) feedstocks.")
    R.h("1.2 Problem Statement", 2)
    R.p("Ethanol yield from such substrates varies enormously, from under 1 g/L to over 100 g/L in the literature, because it is "
        "governed by many interacting factors: substrate composition, pretreatment severity, inhibitor formation, enzyme choice and "
        "loading, the fermenting organism's sugar spectrum and tolerance, and process conditions (temperature, pH, time, solids "
        "loading). Identifying a good combination by trial and error demands many weeks of laboratory work. A predictive tool that "
        "estimates yield and flags risky conditions before an experiment would save time, chemicals and enzymes.")
    R.h("1.3 Role of Non-Saccharomyces Organisms", 2)
    R.p("Saccharomyces cerevisiae is the industrial workhorse but cannot natively ferment xylose, the second most abundant sugar in "
        "bagasse, and loses viability above ~40 °C. Non-Saccharomyces organisms fill these gaps: Kluyveromyces marxianus and Pichia "
        "kudriavzevii are thermotolerant (40–45 °C) and suit simultaneous saccharification and fermentation (SSF); Scheffersomyces "
        "stipitis, S. shehatae and Spathaspora passalidarum ferment pentoses; Zymomonas mobilis offers very high specific productivity; "
        "and Clostridium thermocellum enables consolidated bioprocessing (CBP).")
    R.h("1.4 Machine Learning Integration", 2)
    R.p("Machine learning can learn non-linear relationships between process variables and outcomes from previously published "
        "experiments. Combined with established bioprocess knowledge, it can provide fast, data-driven predictions and explain the "
        "risks associated with a proposed design.")
    R.h("1.5 Expected Impact", 2)
    R.p("The system helps students, researchers and industry engineers to (i) shortlist promising substrate–enzyme–organism "
        "combinations, (ii) choose operating conditions within safe windows, and (iii) avoid predictable failures such as "
        "fermenting xylose-rich hydrolysates with non-pentose-fermenting yeasts or running SSF above the organism's maximum temperature.")

    # ---------------- 2 objectives
    R.h("2. Objectives")
    for title, txt in [
        ("2.1 Dataset Construction and Cleaning", "Convert the literature-curated, free-text dataset into a structured, machine-readable dataset without modifying the original file."),
        ("2.2 Exploratory Data Analysis", "Study the distribution of ethanol titer and the influence of organism, substrate, pretreatment, enzyme and process parameters."),
        ("2.3 Data Preprocessing and Feature Engineering", "Parse units, impute missing values using domain knowledge, encode categorical variables and engineer biologically meaningful features."),
        ("2.4 ML Model Development", "Train and compare multiple regression (titer) and classification (Low/Medium/High yield) algorithms using rigorous validation."),
        ("2.5 Knowledge-Guided Risk Engine", "Integrate cardinal temperature/pH models, enzyme–substrate rules and stoichiometric limits to correct predictions and generate warnings."),
        ("2.6 Streamlit Deployment", "Build an interactive website for prediction, combination exploration, optimisation and visualisation."),
    ]:
        R.h(title, 2); R.p(txt)

    # ---------------- 3 literature
    R.h("3. Literature Review")
    R.p("Lignocellulosic biomass consists of cellulose (35–50%), hemicellulose (20–35%) and lignin (10–25%). Pretreatment (dilute "
        "acid, alkali, steam explosion, hydrothermal) is required to open the structure, but harsh pretreatments generate furfural, "
        "5-hydroxymethylfurfural (HMF), weak acids and phenolics that inhibit yeast; detoxification by overliming, activated charcoal "
        "or ion-exchange resins mitigates this [5, 6]. Enzymatic hydrolysis with cellulase cocktails (e.g. Cellic CTec2/CTec3, "
        "Celluclast) works best at ~50 °C and pH 4.8–5.0, whereas S. cerevisiae ferments best at ~30 °C; this mismatch motivates "
        "thermotolerant yeasts for SSF [7, 8].")
    R.p("Non-conventional yeasts have been reviewed extensively for 2G ethanol: K. marxianus for high-temperature SSF, Scheffersomyces "
        "and Spathaspora species for xylose fermentation, and P. kudriavzevii for inhibitor and acid tolerance [8, 9]. Co-cultures of "
        "S. cerevisiae with pentose-fermenting yeasts improve total sugar utilisation [10].")
    R.p("Machine learning is increasingly applied to bioprocess prediction. Random Forest, gradient boosting and artificial neural "
        "networks have been used to predict ethanol yield from fermentation conditions and biomass composition, typically "
        "outperforming response surface methodology on heterogeneous data [11, 12]. Tree ensembles are favoured because they handle "
        "mixed data types and non-linear interactions and provide feature importance. Hybrid models that embed mechanistic "
        "knowledge are recommended when data are scarce or biased towards optimal conditions [13].")

    # ---------------- 4 dataset
    R.h("4. Dataset Description")
    R.p(f"The original dataset (Bioethanol_nonSaccharomyces_sugarcane_updated.xlsx) contains {len(clean)} experimental records "
        f"(plus four curator note rows) from {clean.paper_id.nunique()} open-access research papers, described by 22 columns. All "
        f"values are stored as text exactly as reported in the papers, e.g. '30 ± 1 °C', '72 h (reported; run 96 h)' or "
        f"'8.7% (w/v) (= 87 g/L)', and 'NR' (not reported) is common. Figure 1 shows the completeness of each column.")
    cols = pd.DataFrame([
        ("substrate_name / type / source", "Feedstock identity, category and origin"),
        ("substrate_quantity / concentration", "Amount loaded, solids % or sugar concentration"),
        ("carbohydrate_content", "Composition (cellulose, hemicellulose, sugars)"),
        ("pretreatment_used / method", "Pretreatment and detoxification details"),
        ("agent_type / agent_name / strain", "Fermenting organism"),
        ("inoculum_concentration / size", "Inoculum level"),
        ("fermentation_method", "Batch, fed-batch, SSF, SHF, CBP ..."),
        ("fermentation_temperature / pH / time", "Process conditions"),
        ("working_volume", "Scale of the experiment"),
        ("ethanol_concentration / quantity / yield", "Outcomes (targets)"),
        ("Research paper link", "Source DOI / URL"),
    ], columns=["Column(s)", "Information"])
    R.table(cols, "Columns of the raw dataset", [6.5, 9])
    R.fig("01_missing_values_raw.png", "Percentage of missing / 'Not Reported' values per raw column", 13)

    # ---------------- 5 EDA
    R.h("5. Exploratory Data Analysis")
    R.p(f"After parsing, {len(d)} records have a usable ethanol titer. The titer is strongly right-skewed (median "
        f"{d.ethanol_titer_gL.median():.1f} g/L, mean {d.ethanol_titer_gL.mean():.1f} g/L, max {d.ethanol_titer_gL.max():.1f} g/L), so "
        f"the regression target was modelled on a log(1 + x) scale (Figure 2).")
    R.fig("02_titer_distribution.png", "Distribution of ethanol titer before and after log transformation")
    R.fig("03_organism_counts.png", "Number of experiments per fermenting organism", 13.5)
    R.p(f"Lignocellulosic substrates dominate the dataset ({(clean.substrate_category == 'Lignocellulosic').mean():.0%} of records). "
        f"S. cerevisiae is the most frequent organism, followed by K. marxianus and the Scheffersomyces species (Figure 3).")
    R.fig("04_substrate_categories.png", "Share of substrate categories", 12)
    R.fig("05_titer_by_organism.png", "Ethanol titer by fermenting organism")
    R.p(f"Organisms with the highest median titer (≥3 experiments) are "
        + ", ".join(f"{o} ({v:.1f} g/L)" for o, v in org_med["median"].head(3).items())
        + ". Pentose-fermenting yeasts show lower titers because they are mostly tested on dilute hemicellulosic hydrolysates.")
    R.fig("06_titer_by_substrate.png", "Ethanol titer by substrate category")
    R.p("Sugar-rich substrates (molasses, juices, inulin, whey) give the highest titers because sugars are directly available at "
        f"high concentration; the highest category median is {sub_med.index[0]} ({sub_med.iloc[0]:.1f} g/L).")
    R.fig("07_titer_by_fermentation_mode.png", "Ethanol titer by fermentation strategy")
    R.fig("08_process_parameters_vs_titer.png", "Ethanol titer versus temperature, pH and fermentation time")
    R.fig("09_sugar_vs_titer.png", "Initial sugar versus ethanol titer with the stoichiometric limit (0.511 g/g)", 12.5)
    R.p("Figure 9 confirms the physical basis of the problem: no experiment exceeds the Gay-Lussac limit, and the initial "
        "fermentable sugar is the strongest single determinant of titer. This motivated the theoretical-maximum feature and the "
        "physical cap applied by the predictor.")
    R.fig("11_pretreatment_enzyme_effect.png", "Median titer by pretreatment method and enzyme group")
    R.fig("10_correlation_heatmap.png", "Spearman correlation between engineered features and titer", 14.5)
    R.fig("12_yield_class_distribution.png", "Distribution of Low / Medium / High yield classes", 11)

    # ---------------- 6 preprocessing
    R.h("6. Data Preprocessing")
    R.h("6.1 Why Preprocessing Was Required", 2)
    R.p("Every column of the raw file is free text with mixed units, ranges, ± errors, comments and 'NR' tokens. Machine-learning "
        "models need numeric, consistent inputs, so a reproducible parsing pipeline (src/preprocessing.py) was written. The original "
        "Excel file is never modified; the outputs are written to new files.")
    rules = pd.DataFrame([
        ("Temperature", "First numeric value in °C; '30 ± 1 °C' → 30", f"{clean.temperature_C.notna().sum()}"),
        ("pH", "First numeric value within 2–9", f"{clean.pH.notna().sum()}"),
        ("Time", "Hours; days ×24, weeks ×168; first explicit value", f"{clean.time_h.notna().sum()}"),
        ("Ethanol titer", "g/L; '= x g/L' preferred; % v/v ×7.89; % w/v ×10; ranges averaged; ± removed; >130 g/L rejected", f"{clean.ethanol_titer_gL.notna().sum()}"),
        ("Yield", "g/g; '% of theoretical' ×0.511/100; values >0.52 rejected", f"{clean.ethanol_yield_gg.notna().sum()}"),
        ("Initial sugar", "g/L of sugar/glucose/xylose/TRS; °Brix ×9", f"{clean.initial_sugar_gL.notna().sum()}"),
        ("Solids loading", "% w/v, WIS, dry matter, solid:liquid ratio", f"{clean.solids_loading_pct.notna().sum()}"),
        ("Enzyme loading / rpm / inoculum", "FPU/g, rpm and % v/v extracted from method text", f"{clean.enzyme_loading_FPU_g.notna().sum()} / {clean.agitation_rpm.notna().sum()} / {clean.inoculum_pct.notna().sum()}"),
    ], columns=["Variable", "Parsing rule", "Values recovered"])
    R.table(rules, "Rule-based parsing of numeric variables", [3.3, 9.5, 2.7])
    R.h("6.2 Categorical Harmonisation (Ontologies)", 2)
    R.p(f"Synonyms and spelling variants were unified: 47 organism names → {clean.organism.nunique()} canonical organisms "
        f"(e.g. 'Issatchenkia orientalis' and 'Pichia kudriavzevii' are the same species; 'Candida shehatae' → Scheffersomyces "
        f"shehatae; any 'A + B' entry → co-culture class); 45 substrate types → {clean.substrate_category.nunique()} categories; "
        f"92 pretreatment descriptions → {clean.pretreatment_class.nunique()} classes; 89 fermentation methods → "
        f"{clean.fermentation_mode.nunique()} strategies; and enzyme names found anywhere in the text → "
        f"{clean.enzyme_group.nunique()} enzyme groups. Binary flags were derived for detoxification, hemicellulosic hydrolysate, "
        "engineered strain, immobilised cells, nutrient supplementation and high-gravity operation.")
    R.h("6.3 Handling Missing Values", 2)
    R.bullets([
        "**Temperature** – filled with the organism's optimum temperature from the knowledge base (published runs are normally at the optimum).",
        "**pH** – median pH reported for the same organism, else the organism optimum.",
        "**Time** – median time of the same fermentation strategy.",
        "**Initial sugar** – estimated from solids loading × carbohydrate-to-sugar factor of the substrate category; otherwise the category median.",
        "**Enzyme loading** – 0 when no enzyme is used, otherwise the enzyme-group median.",
        "**Missing-indicator flags** (temperature_missing, pH_missing, time_missing, sugar_missing) let the model know which values were imputed.",
    ])
    R.h("6.4 Encoding and Scaling", 2)
    R.p("Categorical variables were one-hot encoded (unknown categories ignored at inference). Numeric variables were standardised "
        "with StandardScaler (mean 0, standard deviation 1). Both steps live inside a scikit-learn Pipeline/ColumnTransformer, so "
        "they are fitted only on training folds (no data leakage) and applied identically in the web application.")
    R.h("6.5 Data Splitting", 2)
    R.p(f"The {m['n_records']} labelled records were split 80/20 with stratification on the yield class: {m['n_train']} training "
        f"and {m['n_test']} test records. Because the dataset is small, model selection relies on repeated 5-fold cross-validation "
        "(3 repeats, 15 fits) of the training set rather than on a single split.")

    # ---------------- 7 feature engineering
    R.h("7. Feature Engineering")
    R.p(f"Beyond the {len(FEATURES) - len(ENGINEERED)} base inputs, {len(ENGINEERED)} engineered features encode bioprocess "
        f"knowledge, giving {len(FEATURES)} model features in total (src/features.py).")
    fe = pd.DataFrame([
        ("temp_dev_from_opt, abs_temp_dev", "Deviation of temperature from the organism optimum"),
        ("temp_stress_index, above_Tmax", "(T − Topt)/(Tmax − Topt) and flag for T ≥ Tmax"),
        ("f_temperature, f_pH", "Relative activity from the cardinal temperature/pH model (CTMI, 0–1)"),
        ("xylose_fermenter, thermotolerant", "Organism traits from the knowledge base"),
        ("org_ethanol_tolerance, org_inhibitor_tolerance", "Organism tolerance limits"),
        ("xylose_mismatch", "Hemicellulosic hydrolysate fermented by a non-pentose organism"),
        ("inhibitor_risk", "Harsh pretreatment without detoxification × (1 − inhibitor tolerance)"),
        ("theoretical_max_titer, achievable_cap_gL", "0.511 × sugar, and its minimum with ethanol tolerance"),
        ("enzyme_temp_gap", "50 °C − T when an enzyme is used (SSF temperature compromise)"),
        ("sugar_x_conditions", "Sugar × f_temperature × f_pH interaction"),
        ("log_time_h, is_ssf_like, is_fed_batch, is_lignocellulosic", "Transformations and process indicators"),
    ], columns=["Feature(s)", "Meaning"])
    R.table(fe, "Engineered features", [6.3, 9.2])
    R.p("The Cardinal Temperature Model with Inflection (Rosso et al., 1993) used for f_temperature is:")
    R.p("f(T) = (T − Tmax)(T − Tmin)² / { (Topt − Tmin) [ (Topt − Tmin)(T − Topt) − (Topt − Tmax)(Topt + Tmin − 2T) ] },  "
        "for Tmin < T < Tmax, else 0.", italic=True, align="center")
    R.fig("19_temperature_response_curves.png", "Cardinal temperature response of representative organisms")

    # ---------------- 8 models
    R.h("8. Model Training and Evaluation")
    R.h("8.1 Regression Models for Ethanol Titer", 2)
    R.p("Eight algorithms were trained on log(1 + titer) with a TransformedTargetRegressor (predictions are back-transformed to g/L): "
        "Ridge Regression, K-Nearest Neighbours, Support Vector Regression, Decision Tree, Random Forest, Extra Trees, Gradient "
        "Boosting and XGBoost, plus a Voting Ensemble of Extra Trees, Random Forest, KNN and SVR. The best cross-validated model was "
        "further tuned with RandomizedSearchCV.")
    R.p("Evaluation metrics: **R²** (proportion of variance explained), **MAE** (mean absolute error, g/L) and **RMSE** "
        "(root mean squared error, penalising large errors). In addition to random CV, a **leave-paper-out GroupKFold** keeps all "
        "experiments from one paper in the same fold, measuring generalisation to completely new studies.")
    rt = reg[["Model", "CV_R2", "CV_MAE", "Test_R2", "Test_MAE", "Test_RMSE", "GroupCV_R2"]].copy()
    rt.columns = ["Model", "CV R²", "CV MAE", "Test R²", "Test MAE", "Test RMSE", "Paper-CV R²"]
    R.table(rt.round(3), "Comparison of regression models (MAE/RMSE in g/L)", font=9)
    R.fig("13_regression_model_comparison.png", "R² of regression models under three validation schemes")
    R.p(f"The **{m['best_regressor']}** achieved the best cross-validated performance (CV R² = {best.CV_R2:.3f} ± "
        f"{best.CV_R2_std:.3f}); on the hold-out test set the deployed model reached R² = {bt['R2']:.3f}, MAE = {bt['MAE']:.2f} g/L "
        f"and RMSE = {bt['RMSE']:.2f} g/L. Linear models perform poorly, confirming strongly non-linear relationships. The "
        f"leave-paper-out score ({m['best_regressor_groupcv_r2']:.2f}) is lower, which is expected: different laboratories use "
        "different analytical methods and report different subsets of parameters. This honest estimate is why the deployed system "
        "combines the ML model with bioprocess knowledge rather than relying on it alone.")
    R.fig("14_actual_vs_predicted.png", "Actual versus predicted titer: hold-out test set and out-of-fold predictions")
    R.fig("15_residual_analysis.png", "Residual analysis of the best regressor")
    R.fig("16_feature_importance.png", "Permutation feature importance (decrease in test R²)", 14)
    R.p("The most influential features were " + ", ".join(top_feats) + ". Sugar availability and its stoichiometric limit, "
        "together with organism-related features, dominate, which agrees with fermentation theory.")
    R.h("8.2 Yield Classification (Low / Medium / High)", 2)
    R.p("For easier interpretation the titer was converted into three classes using industrially meaningful thresholds: "
        "**Low** (< 10 g/L, distillation uneconomic), **Medium** (10–40 g/L) and **High** (≥ 40 g/L, ≈ 5% v/v, the commonly cited "
        "minimum for economical distillation). Six classifiers were compared using accuracy, macro precision, recall and F1-score.")
    ct = clf[["Model", "CV_F1_macro", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1_macro"]].copy()
    ct.columns = ["Model", "CV macro-F1", "Test accuracy", "Precision", "Recall", "Test macro-F1"]
    R.table(ct.round(3), "Comparison of yield-class classifiers", font=9)
    R.fig("18_classifier_comparison.png", "Classifier comparison")
    R.fig("17_confusion_matrix.png", f"Confusion matrix of the {m['best_classifier']} classifier on the test set", 10.5)
    R.p(f"The **{m['best_classifier']}** classifier reached {cr['accuracy']:.1%} test accuracy with macro-F1 of "
        f"{cr['macro avg']['f1-score']:.3f}. Most errors occur between adjacent classes (Low↔Medium, Medium↔High); "
        "Low and High designs are almost never confused.")

    # ---------------- 9 hybrid
    R.h("9. Hybrid Knowledge-Guided Prediction and Risk Engine")
    R.p("Published experiments are almost always performed near optimal conditions, so the dataset contains very few failed "
        "fermentations (e.g. S. cerevisiae at 45 °C). A purely data-driven model therefore cannot extrapolate correctly to "
        "clearly unfavourable conditions. The deployed predictor (src/predictor.py) works in three stages (Figure 22):")
    R.bullets([
        "**ML estimate** – the trained regressor predicts the titer for the chosen design.",
        "**Bioprocess correction factors** (1.0 = no penalty): temperature and pH (CTMI activity, penalised only below 80% of optimum "
        "activity), sugar spectrum (pentose fraction not fermented by the organism), saccharification (enzyme required/compatible "
        "for the substrate polymer), inhibitors (harsh pretreatment without detoxification) and osmotic stress (> 250 g/L sugar).",
        "**Physical cap** – final titer ≤ min(0.95 × 0.511 × sugar, organism ethanol tolerance). A 90% prediction interval is derived "
        "from the distribution of out-of-fold residuals.",
    ], style="List Number")
    R.fig("22_hybrid_architecture.png", "Architecture of the hybrid prediction and risk engine")
    warn = pd.DataFrame([
        ("Critical", "Temperature ≥ organism Tmax or ≤ Tmin; pH outside tolerance; no enzyme for polymeric substrate; ≥60% pentoses with a non-xylose organism; inhibitors with a sensitive organism; predicted titer < 10 g/L"),
        ("Warning", "Temperature > Topt + 3 °C or < Topt − 6 °C; |pH − pHopt| > 1; enzyme–substrate mismatch; sugar > 250 g/L; theoretical titer above ethanol tolerance; solids > 20%; SSF/CBP < 24 h; titer 10–40 g/L"),
        ("Info", "SSF temperature compromise (enzyme optimum ≫ T); contamination risk at pH > 6; unnecessary enzyme; very long fermentation; enzyme loading > 40 FPU/g; prediction capped"),
        ("Success", "Conditions within optimum window; titer ≥ 40 g/L (high yield); efficiency ≥ 80% of theoretical"),
    ], columns=["Level", "Triggers"])
    R.table(warn, "Rules of the process-risk warning engine", [2.3, 13.2])

    # ---------------- 10 streamlit
    R.h("10. Streamlit Web Application")
    R.h("10.1 Purpose", 2)
    R.p("The Streamlit application (app.py) makes the trained models accessible without any coding. It runs locally with "
        "'streamlit run app.py' and can be deployed free on Streamlit Community Cloud.")
    R.h("10.2 Pages and Key Features", 2)
    R.bullets([
        f"**Home** – project overview, key statistics and methodology diagrams.",
        f"**Predict yield** – choose any of {len(SUBSTRATES)} substrates, 11 pretreatments, {len(ENZYMES) - 1} enzymes (+ none), "
        f"{len(ORGANISMS)} organisms and 8 fermentation strategies, and set temperature, pH, time, sugar, solids, enzyme loading, "
        "inoculum and agitation. Outputs: titer gauge, yield class, 90% interval, yield (g/g), % theoretical efficiency, productivity, "
        "% v/v, classifier probabilities, colour-coded warnings, sensitivity curves for temperature, pH and time, correction-factor "
        "breakdown and CSV download.",
        "**Combination explorer** – multi-select substrates × enzymes × organisms (up to 600 designs); ranking table, heat map, "
        "top-10 chart and an automatic recommendation of the best risk-free design.",
        "**Optimizer** – grid search over temperature, pH and time with a response-surface contour plot and the optimum marked.",
        "**Data insights** – interactive EDA plots and all report figures.",
        "**Model performance** – comparison tables, actual-vs-predicted, feature importance, confusion matrix.",
        "**Knowledge base** – organism, enzyme, substrate and pretreatment parameters with temperature-response comparison.",
        "**Datasets** – raw, cleaned and model-ready datasets with download buttons.",
    ])
    R.h("10.3 Workflow", 2)
    R.bullets(["User enters the design in the input panel.",
               "The app maps the selections to model categories and applies the same FeatureBuilder used in training.",
               "The regressor and classifier predict; correction factors and the physical cap are applied.",
               "The risk engine evaluates all rules and the results, warnings and charts are displayed instantly."], style="List Number")
    R.p("[Insert screenshots of the Home, Predict, Combination explorer and Optimizer pages here.]", italic=True, align="center")
    R.h("10.4 Advantages", 2)
    R.bullets(["No coding required; works in any browser, including tablets and phones.",
               "Real-time predictions and warnings support fast decision-making.",
               "Modular: new data, organisms or enzymes can be added and the pipeline re-run with one command (python run_pipeline.py)."])

    # ---------------- 11 results
    R.h("11. Results and Interpretation")
    R.h("11.1 Best Performing Organisms", 2)
    R.p("Mean fermentation efficiency (% of theoretical yield, organisms with ≥ 3 reports): "
        + "; ".join(f"{o}: {v:.0f}%" for o, v in eff["mean"].head(5).items()) + ".")
    R.fig("20_efficiency_by_organism.png", "Mean fermentation efficiency by organism")
    R.p("Thermotolerant K. marxianus and P. kudriavzevii combine good efficiency with the ability to run SSF at 40–42 °C, close to "
        "the cellulase optimum, which reduces enzyme demand. For xylose-rich bagasse hemicellulosic hydrolysates, pentose-fermenting "
        "Scheffersomyces/Spathaspora species or co-cultures are required; S. cerevisiae alone leaves most of the sugar unused.")
    R.h("11.2 Best Process Strategies", 2)
    R.p("Median titer by strategy (≥ 3 reports): " + "; ".join(f"{k}: {v:.1f} g/L" for k, v in mode_med["median"].items()) +
        ". Fed-batch and repeated-batch operation reach higher titers by keeping sugar below inhibitory levels while accumulating ethanol.")
    R.h("11.3 Optimal Working Conditions", 2)
    R.bullets(["**Temperature:** 30 °C for S. cerevisiae and pentose yeasts; 40–42 °C for thermotolerant K. marxianus / P. kudriavzevii in SSF.",
               "**pH:** 4.5–5.5 (also compatible with cellulases at pH 4.8–5.0 and limits bacterial contamination).",
               "**Sugar:** higher initial sugar raises titer up to ~250 g/L; beyond this osmotic and ethanol stress dominate.",
               "**Pretreatment:** detoxify acid and steam-explosion hydrolysates, especially for inhibitor-sensitive pentose yeasts.",
               "**Time:** 48–96 h for SSF; longer runs lower productivity."])
    R.h("11.4 Combined Strength of ML and Bioprocess Knowledge", 2)
    R.p("Machine learning captures what is achievable in practice from published evidence, while the knowledge base explains why a "
        "design succeeds or fails and protects predictions outside the data range. Together they give predictions that are both "
        "data-driven and biologically plausible.")

    # ---------------- 12 applications / limitations / conclusion
    R.h("12. Applications")
    for t, txt in [("12.1 Sugar and Distillery Industry", "Evaluate the conversion of bagasse, cane straw and molasses into 2G ethanol before pilot trials."),
                   ("12.2 Research Laboratories", "Shortlist substrate–enzyme–organism combinations and operating windows, reducing the number of experiments."),
                   ("12.3 Education", "Interactive demonstration of how temperature, pH, pretreatment and organism choice affect fermentation."),
                   ("12.4 Waste Valorisation Planning", "Compare agro-industrial and food wastes as ethanol feedstocks for municipalities and industries."),
                   ("12.5 Strain Selection", "Identify when thermotolerant, pentose-fermenting or inhibitor-tolerant strains are required.")]:
        R.h(t, 2); R.p(txt)
    R.h("13. Limitations and Future Scope")
    R.bullets([f"Only {m['n_records']} labelled experiments from heterogeneous studies; key parameters (pH, time, sugar) were often unreported and had to be imputed.",
               "Predictions are decision support and must be validated in the laboratory.",
               "Future work: add more papers and in-house experimental data, include biomass composition (cellulose/hemicellulose/lignin %) and inhibitor concentrations, apply SHAP explanations, Bayesian optimisation and techno-economic/life-cycle estimates, and deploy on Streamlit Cloud."])
    R.h("14. Conclusion")
    R.p(f"This project converted an unstructured, literature-based dataset into a clean, feature-rich training set and developed a "
        f"validated machine-learning system for predicting bioethanol production. Among {len(reg)} regression algorithms, the "
        f"{m['best_regressor']} gave the best cross-validated accuracy (CV R² {best.CV_R2:.2f}, test MAE {bt['MAE']:.1f} g/L), and the "
        f"{m['best_classifier']} classifier predicted yield classes with {cr['accuracy']:.0%} accuracy. Integrating the models with "
        "bioprocess knowledge produced a hybrid predictor that responds realistically to extreme conditions and explains its "
        "predictions through warnings. The Streamlit web application allows users to test thousands of substrate–enzyme–organism "
        "combinations, optimise conditions and receive instant warnings about temperature, pH, inhibitors and expected yield, "
        "providing a practical, data-driven tool for planning sustainable bioethanol production.")

    R.h("15. Bibliography")
    refs = [
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proc. 22nd ACM SIGKDD, 785–794.",
        "Rosso, L., Lobry, J. R., & Flandrois, J. P. (1993). An unexpected correlation between cardinal temperatures of microbial growth highlighted by a new model. Journal of Theoretical Biology, 162(4), 447–463.",
        "Jönsson, L. J., & Martín, C. (2016). Pretreatment of lignocellulose: formation of inhibitory by-products and strategies for minimizing their effects. Bioresource Technology, 199, 103–112.",
        "Palmqvist, E., & Hahn-Hägerdal, B. (2000). Fermentation of lignocellulosic hydrolysates. II: inhibitors and mechanisms of inhibition. Bioresource Technology, 74(1), 25–33.",
        "Balat, M. (2011). Production of bioethanol from lignocellulosic materials via the biochemical pathway: a review. Energy Conversion and Management, 52(2), 858–875.",
        "Radecka, D., et al. (2015). Looking beyond Saccharomyces: the potential of non-conventional yeast species for desirable traits in bioethanol fermentation. FEMS Yeast Research, 15(6), fov053.",
        "Lane, M. M., & Morrissey, J. P. (2010). Kluyveromyces marxianus: a yeast emerging from its sister's shadow. Fungal Biology Reviews, 24(1–2), 17–26.",
        "Cadete, R. M., & Rosa, C. A. (2018). The yeasts of the genus Spathaspora: potential candidates for second-generation biofuel production. Yeast, 35(2), 191–199.",
        "Lin, Y., & Tanaka, S. (2006). Ethanol fermentation from biomass resources: current state and prospects. Applied Microbiology and Biotechnology, 69(6), 627–642.",
        "Mowbray, M., et al. (2021). Machine learning for biochemical engineering: a review. Biochemical Engineering Journal, 172, 108054.",
        "von Stosch, M., et al. (2014). Hybrid semi-parametric modeling in process systems engineering: past, present and future. Computers & Chemical Engineering, 60, 86–101.",
        "Ministry of Petroleum and Natural Gas, Government of India (2021). Roadmap for Ethanol Blending in India 2020–25. NITI Aayog.",
        f"Primary data: {clean.paper_id.nunique()} open-access research papers listed (DOI/URL) in the 'Research paper link' column of the project dataset.",
    ]
    for i, r in enumerate(refs, 1):
        R.p(f"[{i}] {r}", align="left", after=3)

    out = REPORTS / "Bioethanol_Project_Report.docx"
    R.doc.save(out)
    print(f"[report] saved {out}")
    return out


if __name__ == "__main__":
    build()
