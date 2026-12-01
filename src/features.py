"""
Step 2 - Imputation + feature engineering.

FeatureBuilder is fitted on the training data and re-used unchanged at inference time
(Streamlit app), so the website applies exactly the same transformations as training.
"""
import numpy as np
import pandas as pd

from .knowledge_base import ORGANISMS, THEORETICAL_YIELD, ctmi, titer_class

CATEGORICAL = ["substrate_category", "organism", "organism_group", "pretreatment_class", "enzyme_group", "fermentation_mode"]
BINARY_BASE = ["detoxified", "hemicellulosic_hydrolysate", "engineered_strain", "immobilized_cells",
               "nutrient_supplemented", "high_gravity"]
NUMERIC_BASE = ["temperature_C", "pH", "time_h", "initial_sugar_gL", "solids_loading_pct",
                "enzyme_loading_FPU_g", "agitation_rpm", "inoculum_pct"]
ENGINEERED = ["temp_dev_from_opt", "abs_temp_dev", "temp_stress_index", "above_Tmax", "abs_pH_dev",
              "f_temperature", "f_pH", "xylose_fermenter", "thermotolerant", "org_ethanol_tolerance",
              "org_inhibitor_tolerance", "xylose_mismatch", "inhibitor_risk", "log_time_h",
              "theoretical_max_titer", "achievable_cap_gL", "enzyme_temp_gap", "is_lignocellulosic",
              "is_ssf_like", "is_fed_batch", "sugar_x_conditions"]
MISSING_FLAGS = ["temperature_missing", "pH_missing", "time_missing", "sugar_missing"]

FEATURES = CATEGORICAL + BINARY_BASE + NUMERIC_BASE + ENGINEERED + MISSING_FLAGS
NUMERIC_FEATURES = NUMERIC_BASE + ENGINEERED
PASSTHROUGH_FEATURES = BINARY_BASE + MISSING_FLAGS

HARSH_PRETREATMENTS = {"Dilute acid", "Steam explosion", "Hydrothermal", "Combined acid-alkali"}
# fraction of loaded solids that ends up as fermentable sugar (carbohydrate x hydrolysis conversion)
SOLIDS_TO_SUGAR = {"Lignocellulosic": 0.40, "Starch-based": 0.60, "Fruit waste": 0.40, "Algal biomass": 0.25,
                   "Sugar-based": 0.80, "Fructan / inulin": 0.60, "Dairy by-product": 0.70}


def org_profile(name):
    return ORGANISMS.get(name, ORGANISMS["Other non-Saccharomyces yeast"])


class FeatureBuilder:
    def fit(self, df):
        d = df.copy()
        d["organism"] = d["organism"].fillna("Other non-Saccharomyces yeast")
        self.time_by_mode_ = d.groupby("fermentation_mode")["time_h"].median().to_dict()
        self.time_global_ = float(d["time_h"].median())
        self.ph_by_org_ = d.groupby("organism")["pH"].median().dropna().to_dict()
        self.sugar_by_cat_ = d.groupby("substrate_category")["initial_sugar_gL"].median().dropna().to_dict()
        self.sugar_global_ = float(d["initial_sugar_gL"].median())
        self.solids_by_cat_ = d.groupby("substrate_category")["solids_loading_pct"].median().dropna().to_dict()
        self.fpu_by_enz_ = d.groupby("enzyme_group")["enzyme_loading_FPU_g"].median().dropna().to_dict()
        self.rpm_ = float(d["agitation_rpm"].median())
        self.inoc_ = float(d["inoculum_pct"].median())
        return self

    # ------------------------------------------------------------------ imputation
    def impute(self, df):
        d = df.copy()
        d["organism"] = d["organism"].fillna("Other non-Saccharomyces yeast")
        prof = d["organism"].map(org_profile)
        for c in MISSING_FLAGS:
            d[c] = 0
        d["temperature_missing"] = d["temperature_C"].isna().astype(int)
        d["pH_missing"] = d["pH"].isna().astype(int)
        d["time_missing"] = d["time_h"].isna().astype(int)
        d["sugar_missing"] = d["initial_sugar_gL"].isna().astype(int)

        # temperature: literature experiments are usually run at the organism optimum
        d["temperature_C"] = d["temperature_C"].fillna(prof.map(lambda p: p["T_opt"]))
        d["pH"] = d["pH"].fillna(d["organism"].map(self.ph_by_org_)).fillna(prof.map(lambda p: p["pH_opt"]))
        d["time_h"] = d["time_h"].fillna(d["fermentation_mode"].map(self.time_by_mode_)).fillna(self.time_global_)
        solids_fill = d["substrate_category"].map(self.solids_by_cat_)
        d["solids_loading_pct"] = d["solids_loading_pct"].fillna(solids_fill).fillna(10.0)
        # sugar: estimate from solids loading when not reported, else category median
        est = d["solids_loading_pct"] * 10 * d["substrate_category"].map(SOLIDS_TO_SUGAR).fillna(0.4)
        d["initial_sugar_gL"] = d["initial_sugar_gL"].fillna(est.where(d["sugar_missing"] == 1)) \
            .fillna(d["substrate_category"].map(self.sugar_by_cat_)).fillna(self.sugar_global_)
        no_enz = d["enzyme_group"].eq("No enzyme")
        d["enzyme_loading_FPU_g"] = d["enzyme_loading_FPU_g"].where(~no_enz, 0.0) \
            .fillna(d["enzyme_group"].map(self.fpu_by_enz_)).fillna(10.0)
        d["agitation_rpm"] = d["agitation_rpm"].fillna(self.rpm_)
        d["inoculum_pct"] = d["inoculum_pct"].fillna(self.inoc_)
        for c in BINARY_BASE:
            d[c] = d[c].fillna(0).astype(int)
        return d

    # ------------------------------------------------------------------ engineering
    @staticmethod
    def engineer(d):
        d = d.copy()
        prof = d["organism"].map(org_profile)
        T, pH = d["temperature_C"], d["pH"]
        T_opt = prof.map(lambda p: p["T_opt"]); T_max = prof.map(lambda p: p["T_max"])
        d["organism_group"] = prof.map(lambda p: p["group"])
        d["temp_dev_from_opt"] = T - T_opt
        d["abs_temp_dev"] = d["temp_dev_from_opt"].abs()
        d["temp_stress_index"] = (T - T_opt) / (T_max - T_opt)
        d["above_Tmax"] = (T >= T_max).astype(int)
        d["abs_pH_dev"] = (pH - prof.map(lambda p: p["pH_opt"])).abs()
        d["f_temperature"] = [ctmi(t, p["T_min"], p["T_opt"], p["T_max"]) for t, p in zip(T, prof)]
        d["f_pH"] = [ctmi(x, p["pH_min"] - 0.5, p["pH_opt"], p["pH_max"] + 0.5) for x, p in zip(pH, prof)]
        d["xylose_fermenter"] = prof.map(lambda p: int(p["xylose"]))
        d["thermotolerant"] = prof.map(lambda p: int(p["thermo"]))
        d["org_ethanol_tolerance"] = prof.map(lambda p: p["eth_tol"])
        d["org_inhibitor_tolerance"] = prof.map(lambda p: p["inhib_tol"])
        d["xylose_mismatch"] = ((d["hemicellulosic_hydrolysate"] == 1) & (d["xylose_fermenter"] == 0)).astype(int)
        harsh = d["pretreatment_class"].isin(HARSH_PRETREATMENTS) & (d["detoxified"] == 0)
        d["inhibitor_risk"] = harsh.astype(float) * (1 - d["org_inhibitor_tolerance"])
        d["log_time_h"] = np.log1p(d["time_h"])
        d["theoretical_max_titer"] = THEORETICAL_YIELD * d["initial_sugar_gL"]
        d["achievable_cap_gL"] = np.minimum(d["theoretical_max_titer"], d["org_ethanol_tolerance"])
        has_enz = ~d["enzyme_group"].eq("No enzyme")
        d["enzyme_temp_gap"] = np.where(has_enz, 50 - T, 0.0)
        d["is_lignocellulosic"] = d["substrate_category"].eq("Lignocellulosic").astype(int)
        d["is_ssf_like"] = d["fermentation_mode"].isin(["SSF", "Fed-batch SSF", "CBP", "Co-fermentation"]).astype(int)
        d["is_fed_batch"] = d["fermentation_mode"].isin(["Fed-batch", "Fed-batch SSF", "Repeated-batch"]).astype(int)
        d["sugar_x_conditions"] = d["initial_sugar_gL"] * d["f_temperature"] * d["f_pH"]
        return d

    def transform(self, df):
        return self.engineer(self.impute(df))


def build_model_table(clean_df):
    """Returns (model-ready table with targets, fitted FeatureBuilder)."""
    d = clean_df[clean_df["ethanol_titer_gL"].notna()].copy()
    fb = FeatureBuilder().fit(d)
    X = fb.transform(d)
    X["target_log_titer"] = np.log1p(X["ethanol_titer_gL"])
    X["titer_class"] = X["ethanol_titer_gL"].map(titer_class)
    keep = ["record_id", "paper_id", "substrate_name"] + FEATURES + ["ethanol_titer_gL", "target_log_titer", "titer_class",
                                                                   "ethanol_yield_gg"]
    return X[keep].reset_index(drop=True), fb
