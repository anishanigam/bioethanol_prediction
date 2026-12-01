"""
Inference engine used by the Streamlit app.

Hybrid (knowledge-guided) prediction:
    1. ML model -> titer expected for the chosen design (learned from 149 published experiments)
    2. Bioprocess correction factors (cardinal temperature/pH model, enzyme-substrate match,
       pentose utilisation, inhibitors). Published experiments are almost always run close to
       the optimum, so the ML model alone cannot extrapolate to clearly unfavourable conditions.
    3. Physical cap: titer <= 0.511 x sugar (Gay-Lussac) and <= organism ethanol tolerance.
Plus a rule-based risk engine that issues the warnings shown in the UI.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import METRICS_JSON, MODELS
from .features import FEATURES, HARSH_PRETREATMENTS
from .knowledge_base import (ENZYMES, ETHANOL_DENSITY, FERMENTATION_MODES, ORGANISMS, PRETREATMENTS, SUBSTRATES,
                             THEORETICAL_YIELD, ctmi, titer_class)

CLASS_ORDER = ["Low", "Medium", "High"]
CELLULOLYTIC = {"Clostridium thermocellum", "Filamentous fungi"}


@lru_cache(maxsize=1)
def load_artifacts():
    reg = joblib.load(MODELS / "regressor.joblib")
    clf = joblib.load(MODELS / "classifier.joblib")
    fb = joblib.load(MODELS / "feature_builder.joblib")
    metrics = json.loads(METRICS_JSON.read_text())
    return reg, clf, fb, metrics


def default_inputs():
    return dict(substrate="Sugarcane bagasse (pretreated solids)", pretreatment="Dilute acid (H2SO4 / HNO3 / HCl)",
                detoxified=True, enzyme="Cellic CTec2 (Novozymes)", enzyme_loading=20.0,
                organism="Kluyveromyces marxianus", mode="Simultaneous saccharification & fermentation (SSF)",
                temperature=40.0, pH=5.0, time_h=72.0, sugar_gL=60.0, solids_pct=10.0, inoculum_pct=10.0,
                agitation_rpm=150.0, nutrients=True, engineered=False, immobilized=False)


def to_model_row(inp):
    sub = SUBSTRATES[inp["substrate"]]
    org = ORGANISMS[inp["organism"]]
    return {
        "substrate_category": sub["category"],
        "organism": inp["organism"],
        "pretreatment_class": PRETREATMENTS[inp["pretreatment"]]["cls"],
        # an enzyme has no physical role on a substrate that already contains free sugars
        "enzyme_group": "No enzyme" if sub["polymer"] == "free sugar" else ENZYMES[inp["enzyme"]]["group"],
        "fermentation_mode": FERMENTATION_MODES[inp["mode"]],
        "detoxified": int(inp["detoxified"]),
        "hemicellulosic_hydrolysate": int(sub["xyl"] >= 0.5),
        "engineered_strain": int(inp.get("engineered", False) or org["engineered"]),
        "immobilized_cells": int(inp.get("immobilized", False)),
        "nutrient_supplemented": int(inp.get("nutrients", False)),
        "high_gravity": int(inp["sugar_gL"] >= 200),
        "temperature_C": float(inp["temperature"]), "pH": float(inp["pH"]), "time_h": float(inp["time_h"]),
        "initial_sugar_gL": float(inp["sugar_gL"]), "solids_loading_pct": float(inp["solids_pct"]),
        "enzyme_loading_FPU_g": float(inp["enzyme_loading"]) if inp["enzyme"] != "None" and sub["polymer"] != "free sugar" else 0.0,
        "agitation_rpm": float(inp["agitation_rpm"]), "inoculum_pct": float(inp["inoculum_pct"]),
    }


def correction_factors(inp):
    sub, org, enz = SUBSTRATES[inp["substrate"]], ORGANISMS[inp["organism"]], ENZYMES[inp["enzyme"]]
    pre = PRETREATMENTS[inp["pretreatment"]]
    T, pH = inp["temperature"], inp["pH"]
    fT = ctmi(T, org["T_min"], org["T_opt"], org["T_max"])
    fpH = ctmi(pH, org["pH_min"] - 0.5, org["pH_opt"], org["pH_max"] + 0.5)
    f = {}
    # no penalty inside the "comfortable" band (activity >= 80 % of optimum)
    f["Temperature"] = 1.0 if fT >= 0.8 else fT / 0.8
    f["pH"] = 1.0 if fpH >= 0.8 else fpH / 0.8
    # pentose utilisation
    f["Sugar spectrum"] = 1.0 if org["xylose"] else 1 - 0.85 * sub["xyl"]
    # enzymatic saccharification requirement
    poly = sub["polymer"]
    if poly == "free sugar" or inp["organism"] in CELLULOLYTIC:
        f["Saccharification"] = 1.0
    elif inp["enzyme"] == "None":
        if poly == "lactose":
            f["Saccharification"] = 1.0 if inp["organism"].startswith("Kluyveromyces") else 0.15
        elif poly == "inulin":
            f["Saccharification"] = 0.85 if inp["organism"].startswith("Kluyveromyces") else 0.3
        else:
            f["Saccharification"] = 0.25
    elif poly in enz["targets"] or (poly == "pectin" and "cellulose" in enz["targets"]):
        f["Saccharification"] = 1.0
    else:
        f["Saccharification"] = 0.4
    # inhibitors from harsh pretreatment without detox
    inhib = min(1.0, sub["inhib"] * 0.5 + pre["inhib_add"]) * (0 if inp["detoxified"] else 1)
    f["Inhibitors"] = 1 - 0.6 * inhib * (1 - org["inhib_tol"])
    # ethanol / osmotic stress at very high gravity
    f["Osmotic stress"] = 1.0 if inp["sugar_gL"] <= 250 else max(0.6, 1 - (inp["sugar_gL"] - 250) / 300)
    return {k: float(np.clip(v, 0.0, 1.0)) for k, v in f.items()}, fT, fpH


def predict(inp):
    return predict_batch([inp])[0]


def predict_batch(inputs):
    """Vectorised prediction for many designs (one model call for the whole batch)."""
    reg, clf, fb, metrics = load_artifacts()
    X = fb.transform(pd.DataFrame([to_model_row(i) for i in inputs]))[FEATURES]
    X[["temperature_missing", "pH_missing", "time_missing", "sugar_missing"]] = 0
    mls = np.clip(reg.predict(X), 0.0, None)
    probas = clf.predict_proba(X)
    return [_finalise(i, float(ml), p, metrics) for i, ml, p in zip(inputs, mls, probas)]


def _finalise(inp, ml, proba, metrics):
    factors, fT, fpH = correction_factors(inp)
    k = float(np.prod(list(factors.values())))
    org = ORGANISMS[inp["organism"]]
    theo = THEORETICAL_YIELD * inp["sugar_gL"]
    cap = min(0.95 * theo, org["eth_tol"])
    final = min(ml * k, cap)
    q = metrics["interval_log_residuals"]
    lo = max(0.0, np.expm1(np.log1p(final) + q["q05"]))
    hi = min(cap, np.expm1(np.log1p(final) + q["q95"]))
    res = dict(ml_titer=ml, correction=k, factors=factors, titer=final, cap=cap, theoretical=theo,
               capped=ml * k > cap, low=lo, high=max(hi, final),
               yield_gg=final / inp["sugar_gL"] if inp["sugar_gL"] > 0 else 0.0,
               productivity=final / inp["time_h"] if inp["time_h"] > 0 else 0.0,
               abv=final / (ETHANOL_DENSITY * 10), f_temperature=fT, f_pH=fpH,
               klass=titer_class(final), clf_proba=dict(zip(CLASS_ORDER, map(float, proba))))
    res["efficiency_pct"] = 100 * res["yield_gg"] / THEORETICAL_YIELD
    res["warnings"] = risk_assessment(inp, res)
    return res


def risk_assessment(inp, res):
    """Returns list of (level, title, message). level in critical / warning / info / success."""
    W = []
    org, sub, enz = ORGANISMS[inp["organism"]], SUBSTRATES[inp["substrate"]], ENZYMES[inp["enzyme"]]
    pre = PRETREATMENTS[inp["pretreatment"]]
    T, pH, name = inp["temperature"], inp["pH"], inp["organism"]
    mode = FERMENTATION_MODES[inp["mode"]]

    # ---- temperature
    if T >= org["T_max"]:
        W.append(("critical", "Temperature exceeds maximum limit",
                  f"{T:.1f} °C is at/above the maximum growth temperature of {name} ({org['T_max']} °C). Expect cell death, "
                  f"stuck fermentation and near-zero ethanol. Optimum: {org['T_opt']} °C."))
    elif T > org["T_opt"] + 3:
        W.append(("warning", "Above optimum temperature",
                  f"{T:.1f} °C is {T - org['T_opt']:.1f} °C above the optimum ({org['T_opt']} °C) for {name}. Heat stress "
                  f"lowers ethanol tolerance and viability. Consider a thermotolerant strain (K. marxianus, P. kudriavzevii)."))
    elif T <= org["T_min"]:
        W.append(("critical", "Temperature below minimum limit",
                  f"{T:.1f} °C is below the minimum growth temperature ({org['T_min']} °C). Metabolism is essentially arrested."))
    elif T < org["T_opt"] - 6:
        W.append(("warning", "Below optimum temperature",
                  f"Slow kinetics expected: {T:.1f} °C vs optimum {org['T_opt']} °C. Fermentation time must be extended."))
    # ---- pH
    if pH < org["pH_min"] or pH > org["pH_max"]:
        W.append(("critical", "pH outside tolerance range",
                  f"pH {pH:.1f} is outside the viable range {org['pH_min']}-{org['pH_max']} for {name}. High risk of growth inhibition."))
    elif abs(pH - org["pH_opt"]) > 1.0:
        W.append(("warning", "pH deviates from optimum",
                  f"pH {pH:.1f} vs optimum {org['pH_opt']}. Reduced enzyme and glycolytic activity."))
    if pH > 6.0 and org["group"] != "Bacterium":
        W.append(("info", "Contamination risk",
                  "pH above 6 favours lactic/acetic acid bacteria contamination in yeast fermentations."))
    # ---- enzyme / saccharification
    if sub["polymer"] not in ("free sugar",) and inp["enzyme"] == "None" and name not in CELLULOLYTIC \
            and sub["polymer"] not in ("lactose",):
        W.append(("critical", "No saccharifying enzyme",
                  f"{inp['substrate']} contains {sub['polymer']}; without a hydrolytic enzyme the organism cannot access "
                  f"the sugars. Add a suitable enzyme or choose a consolidated-bioprocessing organism."))
    elif inp["enzyme"] != "None" and sub["polymer"] not in enz["targets"] and sub["polymer"] != "free sugar" \
            and not (sub["polymer"] == "pectin" and "cellulose" in enz["targets"]):
        W.append(("warning", "Enzyme–substrate mismatch",
                  f"{inp['enzyme']} targets {', '.join(enz['targets']) or 'nothing'} but the substrate is {sub['polymer']}-rich."))
    elif inp["enzyme"] != "None" and sub["polymer"] == "free sugar":
        W.append(("info", "Enzyme may be unnecessary",
                  "The substrate already contains free fermentable sugars; enzyme addition mainly adds cost."))
    if enz["T_opt"] and mode in ("SSF", "Fed-batch SSF", "Co-fermentation") and enz["T_opt"] - T > 12:
        W.append(("info", "SSF temperature compromise",
                  f"The enzyme works best at ~{enz['T_opt']} °C but fermentation runs at {T:.0f} °C, so hydrolysis runs "
                  f"at reduced rate. Thermotolerant yeasts allow SSF at 40–45 °C."))
    if inp["enzyme"] != "None" and inp["enzyme_loading"] > 40:
        W.append(("info", "High enzyme loading", "Enzyme loadings above ~40 FPU/g rarely pay back and inflate cost."))
    # ---- sugars / pentoses
    if sub["xyl"] >= 0.3 and not org["xylose"]:
        W.append(("critical" if sub["xyl"] >= 0.6 else "warning", "Pentose sugars will not be fermented",
                  f"~{sub['xyl'] * 100:.0f}% of the sugars are pentoses (xylose) but {name} cannot ferment xylose. "
                  f"Use S. stipitis, Spathaspora, engineered S. cerevisiae or a co-culture."))
    if inp["sugar_gL"] > 250:
        W.append(("warning", "Osmotic stress / very high gravity",
                  f"{inp['sugar_gL']:.0f} g/L sugar causes osmotic stress and incomplete fermentation. Use fed-batch feeding."))
    if res["theoretical"] > org["eth_tol"]:
        W.append(("warning", "Ethanol toxicity limit",
                  f"Theoretical titer ({res['theoretical']:.0f} g/L) exceeds the ethanol tolerance of {name} "
                  f"(~{org['eth_tol']} g/L). Fermentation will stop early."))
    # ---- inhibitors
    if pre["cls"] in HARSH_PRETREATMENTS and not inp["detoxified"]:
        lvl = "critical" if org["inhib_tol"] < 0.45 else "warning"
        W.append((lvl, "Inhibitor risk (furfural, HMF, acetic acid)",
                  f"{inp['pretreatment']} without detoxification generates fermentation inhibitors. {name} has "
                  f"{'low' if org['inhib_tol'] < 0.45 else 'moderate'} tolerance. Consider overliming, activated charcoal or ion exchange."))
    if sub["category"] == "Lignocellulosic" and pre["cls"] == "No pretreatment":
        W.append(("warning", "Unpretreated lignocellulose", "Lignin shields cellulose; expect <30% sugar release without pretreatment."))
    # ---- operation
    if inp["time_h"] > 144:
        W.append(("info", "Very long fermentation", "Above 144 h volumetric productivity falls and contamination/ethanol re-assimilation risk rises."))
    if inp["time_h"] < 24 and mode in ("SSF", "Fed-batch SSF", "CBP"):
        W.append(("warning", "Short SSF / CBP time", "Hydrolysis-limited processes usually need 48–96 h to reach maximum titer."))
    if inp["solids_pct"] > 20:
        W.append(("warning", "High solids loading", "Above 20% solids, mixing, mass transfer and water-activity limits reduce conversion."))
    # ---- outcome
    if res["capped"]:
        W.append(("info", "Prediction capped", f"The result was limited to the physical maximum ({res['cap']:.1f} g/L)."))
    if res["titer"] < 10:
        W.append(("critical", "Low ethanol yield expected",
                  f"Predicted {res['titer']:.1f} g/L is below 10 g/L; distillation would be very energy-intensive and uneconomic."))
    elif res["titer"] < 40:
        W.append(("warning", "Moderate yield", f"Predicted {res['titer']:.1f} g/L is below the ~40 g/L (5% v/v) industrial distillation threshold."))
    else:
        W.append(("success", "High ethanol yield", f"Predicted {res['titer']:.1f} g/L is at or above the 40 g/L industrially viable threshold."))
    if res["efficiency_pct"] >= 80:
        W.append(("success", "Excellent conversion efficiency", f"{res['efficiency_pct']:.0f}% of the theoretical maximum yield."))
    if not any(l in ("critical", "warning") for l, *_ in W[:-1]):
        W.insert(0, ("success", "Conditions within optimum window", "Temperature, pH and process design are compatible with the selected organism."))
    order = {"critical": 0, "warning": 1, "info": 2, "success": 3}
    return sorted(W, key=lambda w: order[w[0]])


def sweep(inp, key, values):
    res = predict_batch([dict(inp, **{key: float(v)}) for v in values])
    return pd.DataFrame([dict(value=float(v), titer=r["titer"], ml=r["ml_titer"], low=r["low"], high=r["high"])
                         for v, r in zip(values, res)])


def optimal_conditions(inp):
    org = ORGANISMS[inp["organism"]]
    return dict(T_opt=org["T_opt"], T_range=(org["T_min"], org["T_max"]), pH_opt=org["pH_opt"],
                pH_range=(org["pH_min"], org["pH_max"]))
