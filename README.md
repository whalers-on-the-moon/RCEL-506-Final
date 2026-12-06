# RCEL-506-Final

# Inspiration4 Physiological Stress Profiling: Longitudinal Spaceflight vs. Elite Athletics

An end-to-end biomedical data science pipeline and interactive **Streamlit** web application analyzing longitudinal clinical chemistry and immune cytokine dynamics from the **Inspiration4** all-civilian orbital mission (N=4), benchmarked against an elite terrestrial athlete metabolomics cohort (N=150 across 20 sports).

**Live Application:** [https://rcel-506-final-application-moo.streamlit.app/](https://rcel-506-final-application-moo.streamlit.app/)

---

## Project Overview

1. **Longitudinal Spaceflight Biomarker Analysis:** Evaluates 19 Comprehensive Metabolic Panel (CMP) analytes and 71 Multiplex Serum Immune (Eve Panel) cytokines across seven mission timepoints (`L-92`, `L-44`, `L-3`, `R+1`, `R+45`, `R+82`, and `R+194`) using discrete Type II OLS ANOVA (`Value ~ C(Timepoint)`).
2. **Cross-Cohort Stress Benchmarking:** Harmonizes four shared biochemical markers (`GLUCOSE`, `CREATININE`, `BUN`, and `BILIRUBIN`) between Inspiration4 astronauts (N=4) and elite athletes (N=150) via within-cohort Z-score standardization (`StandardScaler`), joint 2D Principal Component Analysis (`67.63%` cumulative variance), K-Means clustering (k=3), and Euclidean centroid distance ranking (`cdist`).
3. **Interactive Web Dashboard (`app.py`):** Provides a three-tab, 1080p-optimized visual explorer for inspecting individual crew trajectories, ANOVA significance rankings, and cross-cohort PCA stress neighborhoods.

---

## Key Findings

* **Significant Longitudinal Shifts (p < 0.05):**
  * **CMP:** `GLUCOSE` (F = 4.95, p = 0.0027, \eta^2 = 0.586$, surging `+23.0%` at `R+1` to `93.50 mg/dL`) and renal filtration (`eGFR`, p = 0.0337 / 0.0354).
  * **Eve Panel:** `IL-1RA` (F = 5.30, p = 0.0018, \eta^2 = 0.602), `LIF` (F = 3.12, p = 0.0241), and `IL-3` (F = 2.78, p = 0.0376).
* **Athletic Exertion Equivalence (`R+1` Post-Landing):** In joint PCA space (`PC1 = 39.20%`, `PC2 = 28.44%`), the Inspiration4 `R+1` centroid `(+0.459, -0.357)`—driven by an acute post-landing glucose spike (Z = +1.058)—aligns most closely with **Canoe Sprint** (d = 0.294), **Football** (d = 0.386), and **Cycling** (d = 0.523).

---

## Repository Structure

```text
├── app.py                                                          # Final 3-tab Streamlit web application
├── RCEL506_Final_Project.ipynb                                     # 6-stage analytical Jupyter Notebook
├── requirements.txt                                                # Python package dependencies
├── LSDS-8_Comprehensive_Metabolic_Panel_CMP.upload_SUBMITTED.csv   # Inspiration4 CMP dataset (NASA OSDR)
├── LSDS-8_Multiplex_serum.immune.EvePanel_SUBMITTED.csv            # Inspiration4 Eve Panel cytokine dataset
├── 40798_2017_114_MOESM2_ESM.xlsx                                  # Elite terrestrial athlete metabolomics dataset
└── README.md                                                       # Project documentation
