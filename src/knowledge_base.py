"""
Domain knowledge base for the Bioethanol Prediction System.

Cardinal growth parameters, enzyme optima and substrate properties are approximate
values compiled from standard fermentation literature (e.g. Lin & Tanaka 2006;
Balat 2011; Radecka et al. 2015; Nweze et al. 2024). They drive the feature engineering
(deviation-from-optimum features) and the process-risk warning engine in the app.
"""

THEORETICAL_YIELD = 0.511  # g ethanol / g hexose (Gay-Lussac stoichiometry)
ETHANOL_DENSITY = 0.789  # g/mL -> 1 % v/v = 7.89 g/L

# ---------------------------------------------------------------------------
# Fermenting organisms
# T_min / T_opt / T_max in degC, pH_min / pH_opt / pH_max, eth_tol = max titer g/L tolerated
# xylose: can ferment pentoses; inhib_tol: tolerance to furans/phenolics/acetic acid (0-1)
# ---------------------------------------------------------------------------
ORGANISMS = {
    "Saccharomyces cerevisiae": dict(group="Saccharomyces", T_min=12, T_opt=30, T_max=43, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                                     xylose=False, thermo=False, eth_tol=130, inhib_tol=0.6, engineered=False,
                                     note="Industrial benchmark yeast; ferments hexoses only, high ethanol tolerance."),
    "Saccharomyces cerevisiae (engineered)": dict(group="Saccharomyces", T_min=12, T_opt=30, T_max=43, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                                                  xylose=True, thermo=False, eth_tol=120, inhib_tol=0.6, engineered=True,
                                                  note="Recombinant strains carrying XR/XDH or XI pathways for xylose."),
    "Kluyveromyces marxianus": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=40, T_max=47, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                                    xylose=False, thermo=True, eth_tol=80, inhib_tol=0.5, engineered=False,
                                    note="Thermotolerant; ideal for SSF at 40-45 degC; ferments lactose and inulin."),
    "Scheffersomyces stipitis": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=30, T_max=36, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                     xylose=True, thermo=False, eth_tol=45, inhib_tol=0.35, engineered=False,
                                     note="Best native xylose fermenter; needs micro-aerobic conditions; inhibitor sensitive."),
    "Scheffersomyces shehatae": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=30, T_max=36, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                     xylose=True, thermo=False, eth_tol=40, inhib_tol=0.35, engineered=False,
                                     note="(syn. Candida shehatae) pentose-fermenting yeast for hemicellulosic hydrolysates."),
    "Spathaspora spp.": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=32, T_max=38, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                             xylose=True, thermo=False, eth_tol=40, inhib_tol=0.4, engineered=False,
                             note="S. passalidarum: efficient xylose & cellobiose fermentation under oxygen limitation."),
    "Pichia kudriavzevii": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=40, T_max=45, pH_min=2.5, pH_opt=4.5, pH_max=7.0,
                                xylose=False, thermo=True, eth_tol=90, inhib_tol=0.8, engineered=False,
                                note="(syn. Issatchenkia orientalis) thermo- and acid-tolerant, robust to inhibitors."),
    "Wickerhamomyces anomalus": dict(group="Non-Saccharomyces yeast", T_min=12, T_opt=30, T_max=37, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                                     xylose=False, thermo=False, eth_tol=60, inhib_tol=0.6, engineered=False,
                                     note="Stress tolerant, produces aroma esters; often used in co-culture."),
    "Candida tropicalis": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=35, T_max=42, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                               xylose=True, thermo=True, eth_tol=55, inhib_tol=0.55, engineered=False,
                               note="Ferments glucose and partially xylose; moderately thermotolerant."),
    "Meyerozyma caribbica": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=30, T_max=37, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                 xylose=True, thermo=False, eth_tol=45, inhib_tol=0.5, engineered=False,
                                 note="Pentose-assimilating yeast isolated from sugarcane environments."),
    "Ogataea (Hansenula) polymorpha": dict(group="Non-Saccharomyces yeast", T_min=20, T_opt=37, T_max=48, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                           xylose=True, thermo=True, eth_tol=35, inhib_tol=0.45, engineered=False,
                                           note="Thermotolerant methylotrophic yeast; ferments xylose at high temperature."),
    "Other non-Saccharomyces yeast": dict(group="Non-Saccharomyces yeast", T_min=15, T_opt=30, T_max=37, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                          xylose=False, thermo=False, eth_tol=50, inhib_tol=0.45, engineered=False,
                                          note="Metschnikowia, Lindnera, Candida lignosa, Pichia veronae and other isolates."),
    "Zymomonas mobilis": dict(group="Bacterium", T_min=20, T_opt=32, T_max=38, pH_min=4.0, pH_opt=6.0, pH_max=7.5,
                              xylose=False, thermo=False, eth_tol=110, inhib_tol=0.4, engineered=False,
                              note="Entner-Doudoroff pathway; very high specific productivity on glucose/sucrose."),
    "Clostridium thermocellum": dict(group="Bacterium", T_min=45, T_opt=60, T_max=68, pH_min=6.0, pH_opt=7.0, pH_max=8.0,
                                     xylose=False, thermo=True, eth_tol=20, inhib_tol=0.4, engineered=False,
                                     note="Thermophilic cellulolytic anaerobe with cellulosome; used for CBP."),
    "Escherichia coli (engineered)": dict(group="Bacterium", T_min=20, T_opt=37, T_max=42, pH_min=5.5, pH_opt=6.8, pH_max=8.0,
                                          xylose=True, thermo=False, eth_tol=50, inhib_tol=0.35, engineered=True,
                                          note="Ethanologenic E. coli (pdc/adhB); co-ferments hexoses and pentoses."),
    "Filamentous fungi": dict(group="Fungus", T_min=15, T_opt=30, T_max=35, pH_min=4.0, pH_opt=5.5, pH_max=7.0,
                              xylose=True, thermo=False, eth_tol=20, inhib_tol=0.5, engineered=False,
                              note="Fusarium / Acremonium endophytes capable of direct conversion of biomass."),
    "Co-culture (S. cerevisiae + pentose yeast)": dict(group="Co-culture", T_min=15, T_opt=30, T_max=37, pH_min=3.5, pH_opt=5.0, pH_max=6.5,
                                                       xylose=True, thermo=False, eth_tol=90, inhib_tol=0.55, engineered=False,
                                                       note="Hexose + pentose co-fermentation (e.g. with S. stipitis, Spathaspora, C. shehatae)."),
    "Co-culture (S. cerevisiae + other yeast)": dict(group="Co-culture", T_min=15, T_opt=32, T_max=40, pH_min=3.0, pH_opt=5.0, pH_max=7.0,
                                                     xylose=False, thermo=False, eth_tol=110, inhib_tol=0.65, engineered=False,
                                                     note="S. cerevisiae with W. anomalus / K. marxianus / second isolate."),
    "Co-culture (engineered bacterium + yeast)": dict(group="Co-culture", T_min=20, T_opt=34, T_max=40, pH_min=4.5, pH_opt=6.0, pH_max=7.5,
                                                      xylose=True, thermo=False, eth_tol=90, inhib_tol=0.5, engineered=True,
                                                      note="Engineered E. coli with a commercial yeast."),
}

# ---------------------------------------------------------------------------
# Hydrolytic enzymes (for saccharification / SSF). group = encoding used by the model.
# ---------------------------------------------------------------------------
ENZYMES = {
    "None": dict(group="No enzyme", T_opt=None, pH_opt=None, targets=[], fpu_default=0,
                 note="No exogenous enzyme. Only suitable for free sugars (juice, molasses, hydrolysate)."),
    "Cellic CTec2 (Novozymes)": dict(group="Commercial cellulase cocktail", T_opt=50, pH_opt=5.0, targets=["cellulose", "hemicellulose"], fpu_default=20,
                                     note="Cellulase + beta-glucosidase + hemicellulase blend."),
    "Cellic CTec3 (Novozymes)": dict(group="Commercial cellulase cocktail", T_opt=50, pH_opt=5.0, targets=["cellulose", "hemicellulose"], fpu_default=15,
                                     note="Next-generation cocktail with LPMO; robust to inhibitors."),
    "Celluclast 1.5L + Novozym 188": dict(group="Commercial cellulase cocktail", T_opt=50, pH_opt=4.8, targets=["cellulose"], fpu_default=15,
                                          note="Classic T. reesei cellulase supplemented with beta-glucosidase."),
    "Accellerase 1000 (Genencor)": dict(group="Commercial cellulase cocktail", T_opt=50, pH_opt=5.0, targets=["cellulose", "hemicellulose"], fpu_default=15,
                                        note="Whole-broth T. reesei cellulase complex."),
    "Crude cellulase (T. reesei / T. viride)": dict(group="Generic cellulase", T_opt=50, pH_opt=4.8, targets=["cellulose"], fpu_default=10,
                                                    note="In-house or crude fungal cellulase."),
    "Cellulase + beta-glucosidase + pectinase": dict(group="Generic cellulase", T_opt=50, pH_opt=4.8, targets=["cellulose", "pectin"], fpu_default=10,
                                                     note="Suited to fruit-peel and pectin-rich residues."),
    "Endo-xylanase": dict(group="Hemicellulase (xylanase)", T_opt=50, pH_opt=5.5, targets=["hemicellulose"], fpu_default=5,
                          note="Hydrolyses xylan into xylo-oligosaccharides and xylose."),
    "Cellulase + xylanase blend": dict(group="Hemicellulase (xylanase)", T_opt=50, pH_opt=5.0, targets=["cellulose", "hemicellulose"], fpu_default=15,
                                       note="Synergistic deconstruction of cellulose and hemicellulose."),
    "alpha-Amylase + glucoamylase": dict(group="Amylolytic", T_opt=60, pH_opt=5.0, targets=["starch"], fpu_default=0,
                                         note="Liquefaction (85-95 degC) + saccharification (55-60 degC) of starch."),
    "Glucoamylase only": dict(group="Amylolytic", T_opt=60, pH_opt=4.5, targets=["starch"], fpu_default=0,
                              note="Saccharification of pre-liquefied starch / dextrins."),
    "Inulinase": dict(group="Other specialty enzyme", T_opt=50, pH_opt=5.0, targets=["inulin"], fpu_default=0,
                      note="For inulin/fructan-rich crops (Jerusalem artichoke, agave, chicory)."),
    "beta-Galactosidase (lactase)": dict(group="Other specialty enzyme", T_opt=40, pH_opt=6.5, targets=["lactose"], fpu_default=0,
                                         note="Hydrolyses whey lactose for non-lactose-fermenting strains."),
    "Crude fungal cocktail (Aspergillus spp.)": dict(group="Generic cellulase", T_opt=50, pH_opt=5.0, targets=["cellulose", "hemicellulose", "pectin"], fpu_default=10,
                                                     note="On-site produced A. niger / A. tubingensis enzymes."),
}

# ---------------------------------------------------------------------------
# Substrates (app selection) -> category used by the model + typical properties
# sugar_gL: typical fermentable sugar after (pre)treatment; xyl: pentose fraction of sugars
# polymer: what an enzyme must hydrolyse; inhib: baseline inhibitor risk 0-1
# ---------------------------------------------------------------------------
SUBSTRATES = {
    "Sugarcane bagasse (pretreated solids)": dict(category="Lignocellulosic", sugar_gL=60, xyl=0.15, polymer="cellulose", inhib=0.4, solids=10),
    "Sugarcane bagasse hemicellulosic hydrolysate": dict(category="Lignocellulosic", sugar_gL=45, xyl=0.85, polymer="free sugar", inhib=0.8, solids=0),
    "Sugarcane bagasse enzymatic hydrolysate": dict(category="Lignocellulosic", sugar_gL=80, xyl=0.3, polymer="free sugar", inhib=0.4, solids=0),
    "Sugarcane straw / leaves": dict(category="Lignocellulosic", sugar_gL=45, xyl=0.25, polymer="cellulose", inhib=0.4, solids=10),
    "Sugarcane molasses": dict(category="Sugar-based", sugar_gL=180, xyl=0.0, polymer="free sugar", inhib=0.3, solids=0),
    "Sugarcane juice": dict(category="Sugar-based", sugar_gL=160, xyl=0.0, polymer="free sugar", inhib=0.05, solids=0),
    "Sweet sorghum juice": dict(category="Sugar-based", sugar_gL=140, xyl=0.0, polymer="free sugar", inhib=0.05, solids=0),
    "Corncob": dict(category="Lignocellulosic", sugar_gL=60, xyl=0.3, polymer="cellulose", inhib=0.4, solids=10),
    "Corn stover": dict(category="Lignocellulosic", sugar_gL=55, xyl=0.3, polymer="cellulose", inhib=0.4, solids=10),
    "Rice straw": dict(category="Lignocellulosic", sugar_gL=45, xyl=0.25, polymer="cellulose", inhib=0.35, solids=10),
    "Rice husk": dict(category="Lignocellulosic", sugar_gL=30, xyl=0.25, polymer="cellulose", inhib=0.4, solids=10),
    "Wheat straw": dict(category="Lignocellulosic", sugar_gL=50, xyl=0.3, polymer="cellulose", inhib=0.4, solids=10),
    "Wheat bran": dict(category="Lignocellulosic", sugar_gL=45, xyl=0.3, polymer="cellulose", inhib=0.2, solids=10),
    "Brewer's spent grain": dict(category="Lignocellulosic", sugar_gL=35, xyl=0.35, polymer="cellulose", inhib=0.3, solids=5),
    "Willow / wood sawdust": dict(category="Lignocellulosic", sugar_gL=50, xyl=0.2, polymer="cellulose", inhib=0.5, solids=10),
    "Water hyacinth": dict(category="Lignocellulosic", sugar_gL=25, xyl=0.25, polymer="cellulose", inhib=0.25, solids=5),
    "Pineapple leaves / waste": dict(category="Lignocellulosic", sugar_gL=40, xyl=0.2, polymer="cellulose", inhib=0.3, solids=10),
    "Opuntia (prickly pear) cladodes": dict(category="Lignocellulosic", sugar_gL=30, xyl=0.15, polymer="cellulose", inhib=0.15, solids=10),
    "Cassava pulp / starch residue": dict(category="Starch-based", sugar_gL=90, xyl=0.0, polymer="starch", inhib=0.1, solids=15),
    "Sweet potato": dict(category="Starch-based", sugar_gL=120, xyl=0.0, polymer="starch", inhib=0.05, solids=20),
    "Potato processing waste": dict(category="Starch-based", sugar_gL=80, xyl=0.0, polymer="starch", inhib=0.05, solids=15),
    "Food waste (starch-rich)": dict(category="Starch-based", sugar_gL=70, xyl=0.0, polymer="starch", inhib=0.15, solids=15),
    "Jerusalem artichoke (inulin)": dict(category="Fructan / inulin", sugar_gL=150, xyl=0.0, polymer="inulin", inhib=0.05, solids=20),
    "Fruit peel waste (orange, banana, apple)": dict(category="Fruit waste", sugar_gL=50, xyl=0.1, polymer="pectin", inhib=0.3, solids=10),
    "Pomegranate peel": dict(category="Fruit waste", sugar_gL=55, xyl=0.05, polymer="pectin", inhib=0.35, solids=10),
    "Fruit pomace / juice waste": dict(category="Fruit waste", sugar_gL=90, xyl=0.05, polymer="free sugar", inhib=0.1, solids=0),
    "Microalgae biomass": dict(category="Algal biomass", sugar_gL=25, xyl=0.05, polymer="cellulose", inhib=0.2, solids=5),
    "Seaweed (macroalgae)": dict(category="Algal biomass", sugar_gL=30, xyl=0.05, polymer="cellulose", inhib=0.25, solids=10),
    "Cheese whey (lactose)": dict(category="Dairy by-product", sugar_gL=130, xyl=0.0, polymer="lactose", inhib=0.05, solids=0),
}

PRETREATMENTS = {
    "None": dict(cls="No pretreatment", inhib_add=0.0, note="Native substrate; low accessibility for lignocellulose."),
    "Dilute acid (H2SO4 / HNO3 / HCl)": dict(cls="Dilute acid", inhib_add=0.4, note="Solubilises hemicellulose; generates furfural/HMF/acetic acid."),
    "Alkaline (NaOH / KOH / Ca(OH)2 / NH4OH)": dict(cls="Alkaline", inhib_add=0.1, note="Removes lignin; improves cellulose digestibility."),
    "Steam explosion": dict(cls="Steam explosion", inhib_add=0.3, note="Auto-catalytic hemicellulose hydrolysis and fibre disruption."),
    "Hydrothermal / liquid hot water / subcritical water": dict(cls="Hydrothermal", inhib_add=0.2, note="Water-only pretreatment; moderate inhibitors."),
    "Sequential acid + alkali": dict(cls="Combined acid-alkali", inhib_add=0.25, note="Hemicellulose and lignin removal in two stages."),
    "Alkaline peroxide / oxidative": dict(cls="Oxidative", inhib_add=0.1, note="NaOH + H2O2 delignification."),
    "Microwave / organosolv / ionic": dict(cls="Microwave / organosolv", inhib_add=0.15, note="Advanced pretreatments with short residence time."),
    "Thermal / cooking / liquefaction": dict(cls="Thermal / cooking", inhib_add=0.05, note="For starch, juice and food substrates."),
    "Enzymatic only": dict(cls="Enzymatic", inhib_add=0.0, note="Direct enzymatic hydrolysis without chemical step."),
    "Biological (fungal / bacterial)": dict(cls="Biological", inhib_add=0.0, note="White-rot fungi or bacterial saccharification."),
}

FERMENTATION_MODES = {
    "Batch (SHF)": "Batch",
    "Fed-batch": "Fed-batch",
    "Simultaneous saccharification & fermentation (SSF)": "SSF",
    "Fed-batch SSF / PSSF": "Fed-batch SSF",
    "Co-fermentation (SSCF / co-culture)": "Co-fermentation",
    "Consolidated bioprocessing (CBP)": "CBP",
    "Repeated-batch / cell recycle": "Repeated-batch",
    "Solid-state fermentation": "Solid-state",
}

# Yield classes on ethanol titer (g/L). 40 g/L (~5 % v/v) is the commonly cited minimum
# for economically viable distillation; below 10 g/L recovery is very energy intensive.
TITER_CLASSES = [(0, 10, "Low"), (10, 40, "Medium"), (40, 1e9, "High")]


def titer_class(titer):
    for lo, hi, name in TITER_CLASSES:
        if lo <= titer < hi:
            return name
    return "High"


def ctmi(x, xmin, xopt, xmax):
    """Cardinal model with inflection (Rosso et al., 1993). Returns 0..1."""
    if x is None or x <= xmin or x >= xmax:
        return 0.0
    num = (x - xmax) * (x - xmin) ** 2
    den = (xopt - xmin) * ((xopt - xmin) * (x - xopt) - (xopt - xmax) * (xopt + xmin - 2 * x))
    if den == 0:
        return 0.0
    return float(max(0.0, min(1.0, num / den)))
