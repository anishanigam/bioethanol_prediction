# Presentation guide (≈15 slides, 12–15 min)

All images are in `reports/figures/` (300 dpi PNG, so they stay sharp on a projector).
Suggested split for 3 speakers: slides 1–5, 6–10, 11–15.

| # | Slide title | Content / talking points | Figure |
|---|---|---|---|
| 1 | Title | Project title, team, guide, department | n/a |
| 2 | Motivation | EBP-20 target in India; 2G ethanol from bagasse and wastes; yield depends on many interacting factors; experiments are slow and costly | n/a |
| 3 | Problem statement & objectives | Predict titer, yield and risk before experimenting; the six objectives | n/a |
| 4 | Why non-*Saccharomyces*? | Thermotolerance (K. marxianus), pentose fermentation (S. stipitis, Spathaspora), inhibitor tolerance (P. kudriavzevii) | `19_temperature_response_curves.png` |
| 5 | Methodology | End-to-end pipeline | `21_methodology_pipeline.png` |
| 6 | Dataset & the challenge | 172 experiments, 90 papers (149 with a titer, from 79 papers), 22 free-text columns, many NR values | `01_missing_values_raw.png` |
| 7 | Data cleaning | Regex rules (± removed, % v/v ×7.89, days→h), ontologies (47 organism names → 19) | table from report section 6 |
| 8 | EDA 1 | Skewed titer → log transform; class thresholds 10/40 g/L | `02_titer_distribution.png`, `12_yield_class_distribution.png` |
| 9 | EDA 2 | Organism & substrate effects; sugar vs the stoichiometric limit | `05_titer_by_organism.png`, `09_sugar_vs_titer.png` |
| 10 | Feature engineering | 45 features (21 engineered); CTMI, inhibitor risk, xylose mismatch, theoretical cap | `10_correlation_heatmap.png` |
| 11 | Model comparison | Regressors under 3 validation schemes; best model and metrics | `13_regression_model_comparison.png` |
| 12 | Model evaluation | Actual vs predicted, feature importance, confusion matrix | `14_actual_vs_predicted.png`, `16_feature_importance.png`, `17_confusion_matrix.png` |
| 13 | Hybrid predictor & warnings | Why hybrid (publication bias toward optimal conditions); correction factors; warning levels | `22_hybrid_architecture.png` |
| 14 | Live demo: Streamlit | Predict page → push temperature above Tmax (critical warning) → Combination explorer → Optimizer | screenshots |
| 15 | Results, applications, conclusion | Best organisms/strategies, applications, limitations, future scope | `20_efficiency_by_organism.png` |

## Demo script (2–3 minutes)
1. **Predict page:** default design (bagasse + dilute acid + CTec2 + *K. marxianus*, SSF 40 °C) gives a medium/high yield with an SSF note.
2. Switch the organism to *S. cerevisiae* while keeping 40 °C. You get an "Above optimum temperature" warning. Now drag the temperature to 45 °C: the **"Temperature exceeds maximum limit"** critical warning appears and the titer collapses to ~0.
3. Choose **Sugarcane bagasse hemicellulosic hydrolysate** with *S. cerevisiae*. The **pentose** warning appears. Switch to *S. stipitis* or the co-culture and the warning clears.
4. Untick **Detoxified**. The inhibitor warning appears.
5. **Combination explorer:** run the default selection and show the recommendation and the heatmap.
6. **Optimizer:** run it and show the response surface and the optimum star.

## Likely viva questions
- *Why is R² not 0.9?* The data comes from 90 papers by different labs, with different analytics and many unreported parameters. We report honest repeated CV and leave-paper-out scores, not one lucky split.
- *Why the log transform?* The titer is right-skewed; the log stabilises variance, and predictions are back-transformed to g/L.
- *Why hybrid?* Papers publish successful, near-optimal runs, so pure ML has never "seen" a yeast dying at 45 °C. Knowledge-based factors and stoichiometric caps fix this.
- *How do you avoid data leakage?* Scaling and encoding sit inside a Pipeline that is fitted only on training folds; the test set is held out; GroupKFold is done by paper.
- *What is the theoretical yield?* C6H12O6 → 2 C2H5OH + 2 CO2, so 0.511 g ethanol per g glucose.
