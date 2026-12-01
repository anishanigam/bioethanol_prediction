from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

RAW_XLSX = DATA_RAW / "Bioethanol_nonSaccharomyces_sugarcane_updated.xlsx"
CLEAN_CSV = DATA_PROCESSED / "bioethanol_clean.csv"
FEATURES_CSV = DATA_PROCESSED / "bioethanol_model_ready.csv"
METRICS_JSON = REPORTS / "metrics.json"

RANDOM_STATE = 42

for p in (DATA_PROCESSED, MODELS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
