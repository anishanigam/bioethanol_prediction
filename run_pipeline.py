"""
One-command reproducible pipeline:
    python run_pipeline.py
raw Excel -> cleaned CSV -> model-ready CSV + trained models -> figures -> Word report
"""
from src import build_report, make_figures, preprocessing, train

if __name__ == "__main__":
    print("=" * 70, "\n STEP 1/4  Data cleaning\n" + "=" * 70)
    preprocessing.run()
    print("=" * 70, "\n STEP 2/4  Feature engineering + model training\n" + "=" * 70)
    train.run()
    print("=" * 70, "\n STEP 3/4  Figures\n" + "=" * 70)
    make_figures.run()
    print("=" * 70, "\n STEP 4/4  Project report\n" + "=" * 70)
    build_report.build()
    print("\nDone. Launch the website with:  streamlit run app.py")
