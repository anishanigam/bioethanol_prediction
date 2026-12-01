"""
Step 1 - Data cleaning.

Reads the ORIGINAL literature-curated Excel file (never modified) and produces a clean,
structured table: data/processed/bioethanol_clean.csv

The raw sheet stores most values as free text ("30 +/- 1 degC", "8.7% (w/v) (= 87 g/L)",
"72 h (reported; run 96 h)", "NR" ...). Every column is parsed with explicit, auditable rules.
"""
import re
import numpy as np
import pandas as pd

from .config import RAW_XLSX, CLEAN_CSV
from .knowledge_base import THEORETICAL_YIELD, ETHANOL_DENSITY

NA_TOKENS = {"", "nr", "uc", "nan", "none", "n/a", "na", "-"}
NUM = r"(\d+(?:\.\d+)?)"


def _txt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v).strip()
    # drop experimental error terms: "20.92 ± 0.16 g/L" -> "20.92 g/L"
    s = re.sub(r"\s*(?:±|\+/-|\+-)\s*\d+(?:\.\d+)?", "", s)
    return "" if s.lower() in NA_TOKENS else s


def _first_num(s):
    m = re.search(NUM, s.replace(",", "."))
    return float(m.group(1)) if m else np.nan


# ----------------------------------------------------------------- numeric parsers
def parse_temperature(v):
    s = _txt(v)
    if not s:
        return np.nan
    t = _first_num(s)
    return t if 10 <= t <= 80 else np.nan


def parse_ph(v):
    s = _txt(v)
    if not s:
        return np.nan
    p = _first_num(s)
    return p if 2 <= p <= 9 else np.nan


def parse_time_h(v):
    s = _txt(v).lower()
    if not s:
        return np.nan
    m = re.search(NUM + r"\s*h", s)  # prefer the first explicit hour value
    if m:
        return float(m.group(1))
    m = re.search(NUM + r"\s*(day|days|d\b)", s)
    if m:
        return float(m.group(1)) * 24
    m = re.search(NUM + r"\s*week", s)
    if m:
        return float(m.group(1)) * 168
    if "week" in s:
        return 168.0
    return np.nan


def parse_volume_ml(v):
    s = _txt(v).lower()
    if not s or s.startswith("nr"):
        return np.nan
    m = re.search(NUM + r"\s*(ml|l\b|l |dm)", s.replace("-", " "))
    if not m:
        return np.nan
    val = float(m.group(1))
    return val if m.group(2) == "ml" else val * 1000


def parse_titer_gL(v):
    """Ethanol concentration -> g/L. Handles g/L, % v/v, % w/v, g/100 mL, ranges."""
    s = _txt(v)
    if not s:
        return np.nan
    low = s.lower()
    m = re.search(r"=\s*" + NUM + r"\s*g/l", low)  # "8.7% (w/v) (= 87 g/L)"
    if m:
        return float(m.group(1))
    m = re.search(NUM + r"\s*[-–]\s*" + NUM + r"\s*g/l", low)  # range
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.search(NUM + r"\s*g/l", low)
    if m:
        return float(m.group(1))
    m = re.search(NUM + r"\s*g/100\s*ml", low)
    if m:
        return float(m.group(1)) * 10
    m = re.search(NUM + r"\s*%\s*\(?v/v", low)
    if m:
        return float(m.group(1)) * ETHANOL_DENSITY * 10
    m = re.search(NUM + r"\s*%", low)
    if m and "as reported" not in low:  # % w/v or w/w
        return float(m.group(1)) * 10
    return np.nan


def parse_yield_gg(v):
    s = _txt(v)
    if not s:
        return np.nan
    low = s.lower()
    m = re.search(NUM + r"\s*(?:\+-|±\s*\d+(?:\.\d+)?\s*)?\s*g\s*(?:ethanol\s*)?/\s*g", low)
    if m:
        y = float(m.group(1))
        return y if 0 < y <= THEORETICAL_YIELD + 0.01 else np.nan
    m = re.search(NUM + r"\s*%\s*(?:of\s*)?(?:the\s*)?theoretical", low) or re.search(NUM + r"\s*%\s*(?:fermentation\s*)?efficiency", low)
    if m:
        return round(float(m.group(1)) / 100 * THEORETICAL_YIELD, 4)
    return np.nan


def parse_initial_sugar(conc, carb):
    """Fermentable sugar available at start (g/L) when stated explicitly."""
    for raw in (conc, carb):
        s = _txt(raw).lower()
        if not s:
            continue
        m = re.search(NUM + r"\s*°?\s*brix", s)
        if m:
            return float(m.group(1)) * 10 * 0.9  # ~90 % of Brix solids are sugars
        if re.search(r"sugar|glucose|xylose|lactose|trs|carbohydrate|sucrose|inulin", s):
            words = r"(?:sugars?|glucose|xylose|lactose|trs|carbohydrates?|sucrose|inulin)"
            cands = [m for m in (re.search(words + r"[^0-9]{0,25}" + NUM + r"\s*g/l", s),
                                 re.search(NUM + r"\s*g/l\s*(?:of\s*)?(?:total\s*)?(?:reducing\s*)?(?:fermentable\s*)?" + words, s)) if m]
            if cands:
                return float(min(cands, key=lambda m: m.start()).group(1))
            m = re.search(NUM + r"\s*g\s*(?:sugar)?\s*/\s*100\s*ml", s) or re.search(NUM + r"\s*g%\s*sugar", s)
            if m:
                return float(m.group(1)) * 10
            m = re.search(NUM + r"\s*%\s*\(?w/[vw]\)?\s*(?:total\s*)?sugars?", s) or re.search(NUM + r"\s*%\s*total sugars", s)
            if m:
                return float(m.group(1)) * 10
        elif re.search(r"g/l", s) and re.search(r"medium|hydrolysate", s):
            return _first_num(s)
    return np.nan


def parse_solids_pct(conc):
    s = _txt(conc).lower()
    if not s or re.search(r"sugar|glucose|xylose|lactose|trs", s):
        return np.nan
    m = re.search(NUM + r"\s*%", s)
    if m:
        v = float(m.group(1))
        return v if v <= 40 else np.nan
    m = re.search(r"1:\s*" + NUM, s)  # solid:liquid ratio 1:x
    if m:
        return round(100 / (1 + float(m.group(1))), 1)
    m = re.search(NUM + r"\s*g/l", s)
    if m and re.search(r"biomass|dry|solid|algae|cellulosic", s):
        return float(m.group(1)) / 10
    return np.nan


def parse_fpu(text):
    m = re.search(NUM + r"\s*fpu", text.lower())
    return float(m.group(1)) if m else np.nan


def parse_rpm(text):
    m = re.search(NUM + r"\s*rpm", text.lower())
    if m:
        v = float(m.group(1))
        return v if v <= 400 else np.nan
    if "static" in text.lower():
        return 0.0
    return np.nan


def parse_inoculum_pct(v):
    s = _txt(v).lower()
    if not s:
        return np.nan
    m = re.search(NUM + r"\s*%", s)
    if m:
        v = float(m.group(1))
        return v if v <= 30 else np.nan
    return np.nan


# ----------------------------------------------------------------- categorical normalisers
def canon_organism(name, atype):
    n = _txt(name).lower()
    t = _txt(atype).lower()
    if not n:
        return np.nan
    multi = "+" in n or " then " in n or "co-culture" in t
    if multi:
        if "coli" in n:
            return "Co-culture (engineered bacterium + yeast)"
        if re.search(r"stipitis|shehatae|spathaspora|passalidarum", n):
            return "Co-culture (S. cerevisiae + pentose yeast)"
        return "Co-culture (S. cerevisiae + other yeast)"
    if "coli" in n:
        return "Escherichia coli (engineered)"
    if "cerevisiae" in n:
        return "Saccharomyces cerevisiae (engineered)" if ("recombinant" in n or "engineered" in t) else "Saccharomyces cerevisiae"
    rules = [
        ("marxianus", "Kluyveromyces marxianus"),
        ("stipitis", "Scheffersomyces stipitis"),
        ("shehatae", "Scheffersomyces shehatae"),
        ("spathaspora", "Spathaspora spp."),
        ("kudriavzevii", "Pichia kudriavzevii"),
        ("issatchenkia", "Pichia kudriavzevii"),
        ("wickerhamomyces", "Wickerhamomyces anomalus"),
        ("tropicalis", "Candida tropicalis"),
        ("meyerozyma", "Meyerozyma caribbica"),
        ("hansenula", "Ogataea (Hansenula) polymorpha"),
        ("zymomonas", "Zymomonas mobilis"),
        ("clostridium", "Clostridium thermocellum"),
        ("fusarium", "Filamentous fungi"),
        ("acremonium", "Filamentous fungi"),
        ("scheffersomyces", "Scheffersomyces shehatae"),
    ]
    for key, val in rules:
        if key in n:
            return val
    return "Other non-Saccharomyces yeast"


def canon_substrate_category(name, stype):
    s = (_txt(name) + " | " + _txt(stype)).lower()
    if not s.strip(" |"):
        return np.nan
    if re.search(r"whey|lactose|dairy|cheese|milk", s):
        return "Dairy by-product"
    if re.search(r"alga|seaweed|scenedesmus|chlorella|laminaria", s):
        return "Algal biomass"
    if re.search(r"artichoke|inulin|fructan|agave", s):
        return "Fructan / inulin"
    if re.search(r"molasses|juice|sucrose|sugar-based|syrup|cane juice", s) and "bagasse" not in s:
        return "Sugar-based"
    if re.search(r"starch|potato|cassava|grain flour|food waste|avocado seed", s) and "spent grain" not in s:
        return "Starch-based"
    if re.search(r"fruit|peel|pomace|pomegranate|banana|orange|apple|kiwi|date", s):
        return "Fruit waste"
    return "Lignocellulosic"


def classify_pretreatment(used, method):
    u = _txt(used).lower()
    m = _txt(method).lower()
    if u == "no" or re.search(r"^none|no chemical|without pretreatment|direct fermentation", m):
        if re.search(r"cook|heat|autoclav|pasteur|liquef", m):
            return "Thermal / cooking"
        return "No pretreatment"
    if not m:
        return "Not reported" if u != "yes" else "Other / unspecified"
    acid = re.search(r"acid|h2so4|h₂so₄|hno3|hno₃|hcl|oxalic|sporl|bisulfite", m)
    alk = re.search(r"naoh|koh|alkal|ca\(oh\)|nh4oh|lime", m)
    if re.search(r"h2o2|peroxide", m):
        return "Oxidative"
    if re.search(r"steam", m):
        return "Steam explosion"
    if acid and alk:
        return "Combined acid-alkali"
    if re.search(r"microwave|organosolv|ionic|sonicat|ultrasound", m):
        return "Microwave / organosolv"
    if re.search(r"hydrothermal|autohydrolysis|subcritical|hot-water|hot water|htc", m):
        return "Hydrothermal"
    if acid:
        return "Dilute acid"
    if alk:
        return "Alkaline"
    if re.search(r"thermobifida|aspergillus ellipticus|fungal|biological", m):
        return "Biological"
    if re.search(r"cook|heat|thermal|autoclav|pasteur|liquef|boil|extraction|press|grind", m):
        return "Thermal / cooking"
    if re.search(r"enzym|cellulase|xylanase|amylase|lactase|saccharif", m):
        return "Enzymatic"
    return "Other / unspecified"


def classify_enzyme(text):
    t = text.lower()
    if re.search(r"ctec|celluclast|accellerase|novozym", t):
        return "Commercial cellulase cocktail"
    if re.search(r"xylanase", t):
        return "Hemicellulase (xylanase)"
    if re.search(r"amylase|glucoamylase|amg|spirizyme|liquozyme|glucosidase.*starch", t):
        return "Amylolytic"
    if re.search(r"inulinase|lactase|galactosidase", t):
        return "Other specialty enzyme"
    if re.search(r"cellulase|fpu|enzyme cocktail|enzymatic hydrolysis|saccharification|ssf|presaccharif|pectinase", t):
        return "Generic cellulase"
    return "No enzyme"


def classify_mode(method):
    m = _txt(method).lower()
    if not m:
        return "Batch"
    if "solid-state" in m or "solid state" in m:
        return "Solid-state"
    if "consolidated" in m or "cbp" in m or "direct ethanol production from biomass" in m:
        return "CBP"
    if "repeated" in m or "recycle" in m:
        return "Repeated-batch"
    if re.search(r"co-fermentation|co-culture|sscf|cofermentation", m):
        return "Co-fermentation"
    ssf = re.search(r"ssf|simultaneous saccharification|pssf|ossf", m)
    fed = re.search(r"fed-batch|fed batch", m)
    if ssf and fed:
        return "Fed-batch SSF"
    if ssf:
        return "SSF"
    if fed:
        return "Fed-batch"
    return "Batch"


def detox_flag(method):
    m = _txt(method).lower()
    if re.search(r"non-detox|not detox|without detox|no detox|undetox|used raw", m):
        return 0
    return int(bool(re.search(r"detox|overlim|charcoal|ion-exchange|resin|laccase", m)))


# ----------------------------------------------------------------- main
def load_raw():
    df = pd.read_excel(RAW_XLSX)
    # trailing rows of the sheet are curator notes, not experiments
    df = df[df["agent_name"].notna() | df["ethanol_concentration"].notna()].copy()
    df = df[~df["substrate_name"].astype(str).str.startswith(("Note:", "Rows "))]
    return df.reset_index(drop=True)


def clean(df_raw):
    d = pd.DataFrame(index=df_raw.index)
    d["record_id"] = np.arange(1, len(df_raw) + 1)
    d["paper_id"] = df_raw["Research paper link"].astype(str).str.strip().factorize()[0] + 1
    d["substrate_name"] = df_raw["substrate_name"].fillna("Not reported").astype(str).str.strip()
    d["substrate_category"] = [canon_substrate_category(a, b) for a, b in zip(df_raw.substrate_name, df_raw.substrate_type)]
    d["organism"] = [canon_organism(a, b) for a, b in zip(df_raw.agent_name, df_raw.agent_type)]
    d["organism_raw"] = df_raw["agent_name"].astype(str)
    d["pretreatment_class"] = [classify_pretreatment(a, b) for a, b in zip(df_raw.pretreatment_used, df_raw.pretreatment_method)]

    all_text = (df_raw[["substrate_name", "substrate_concentration", "carbohydrate_content",
                        "pretreatment_method", "fermentation_method"]].fillna("").astype(str).agg(" | ".join, axis=1))
    d["enzyme_group"] = [classify_enzyme(t) for t in all_text]
    d["fermentation_mode"] = [classify_mode(m) for m in df_raw.fermentation_method]
    d["detoxified"] = [detox_flag(m) for m in df_raw.pretreatment_method]
    low = all_text.str.lower()
    d["hemicellulosic_hydrolysate"] = low.str.contains(r"hemicellulos|xylose-rich|xylose \d|liquor").astype(int)
    d["engineered_strain"] = (df_raw["agent_type"].astype(str).str.contains("engineered", case=False)
                              | df_raw["agent_name"].astype(str).str.contains("recombinant|engineered", case=False)
                              | df_raw["strain"].astype(str).str.contains("shuffled|recombinant|engineered", case=False)).astype(int)
    d["immobilized_cells"] = df_raw["agent_type"].astype(str).str.contains("immobil", case=False).astype(int)
    d["nutrient_supplemented"] = low.str.contains(r"yeast extract|peptone|\(nh4\)2so4|urea|nutrient|malt extract").astype(int)
    d["high_gravity"] = low.str.contains(r"high[- ]gravity|vhg").astype(int)

    d["temperature_C"] = df_raw["fermentation_temperature"].map(parse_temperature)
    d["pH"] = df_raw["fermentation_pH"].map(parse_ph)
    d["time_h"] = df_raw["fermentation_time"].map(parse_time_h)
    d["working_volume_mL"] = df_raw["working_volume"].map(parse_volume_ml)
    d["initial_sugar_gL"] = [parse_initial_sugar(a, b) for a, b in zip(df_raw.substrate_concentration, df_raw.carbohydrate_content)]
    d["solids_loading_pct"] = df_raw["substrate_concentration"].map(parse_solids_pct)
    d["enzyme_loading_FPU_g"] = [parse_fpu(t) for t in all_text]
    d["agitation_rpm"] = [parse_rpm(_txt(t)) for t in df_raw.fermentation_method]
    d["inoculum_pct"] = df_raw["inoculum_size"].map(parse_inoculum_pct)

    d["ethanol_titer_gL"] = df_raw["ethanol_concentration"].map(parse_titer_gL)
    d["ethanol_yield_gg"] = df_raw["ethanol_yield"].map(parse_yield_gg)
    d.loc[d["ethanol_titer_gL"] > 130, "ethanol_titer_gL"] = np.nan  # physically implausible / mis-reported
    d["theoretical_efficiency_pct"] = (d["ethanol_yield_gg"] / THEORETICAL_YIELD * 100).round(1)
    d["productivity_gLh"] = (d["ethanol_titer_gL"] / d["time_h"]).round(3)
    d["paper_link"] = df_raw["Research paper link"].astype(str)
    return d


def run():
    raw = load_raw()
    clean_df = clean(raw)
    clean_df.to_csv(CLEAN_CSV, index=False)
    print(f"[preprocessing] raw rows: {len(raw)} -> clean rows: {len(clean_df)} saved to {CLEAN_CSV.name}")
    return clean_df


if __name__ == "__main__":
    run()
