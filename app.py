import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.formula.api import ols
import streamlit as st

st.set_page_config(
    page_title="Inspiration4 vs. Elite Athletes | Biomarker Explorer",
    layout="wide",
)

# Fixed top padding so Streamlit's top toolbar never clips the page title
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.6rem !important;
            padding-bottom: 0.75rem !important;
        }
        h1 {
            font-size: 1.5rem !important;
            line-height: 1.3 !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0.35rem !important;
        }
        div[data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        div[data-testid="stMetricLabel"] { font-size: 0.8rem !important; }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; margin-bottom: 0.5rem; }
        .stTabs [data-baseweb="tab"] { padding: 6px 16px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

FILES = {
    "CMP": "LSDS-8_Comprehensive_Metabolic_Panel_CMP.upload_SUBMITTED.csv",
    "EVE": "LSDS-8_Multiplex_serum.immune.EvePanel_SUBMITTED.csv",
    "ATH": "40798_2017_114_MOESM2_ESM.xlsx",
}

SHARED_FEATURES = ["GLUCOSE", "CREATININE", "BUN", "BILIRUBIN"]

CHRONOLOGICAL_TIMEPOINTS = [
    "L-92",
    "L-44",
    "L-3",
    "R+1",
    "R+45",
    "R+82",
    "R+194",
]

TP_DESCRIPTIONS = {
    "L-92": "L-92 (92d Pre-Flight)",
    "L-44": "L-44 (44d Pre-Flight)",
    "L-3": "L-3 (3d Pre-Flight)",
    "R+1": "R+1 (1d Post-Landing)",
    "R+45": "R+45 (45d Recovery)",
    "R+82": "R+82 (82d Recovery)",
    "R+194": "R+194 (194d Recovery)",
}

TIMEPOINT_DAYS_82 = {
    "L-92": -92,
    "L-44": -44,
    "L-3": -3,
    "R+1": 4,
    "R+45": 48,
    "R+82": 85,
}
TIMEPOINT_DAYS_194 = {
    **TIMEPOINT_DAYS_82,
    "R+194": 197,
}


# ---------------------------------------------------------------------------
# Cached Data Loaders & Analytical Pipeline
# ---------------------------------------------------------------------------
@st.cache_data
def parse_panel_csv(file_path):
  df_raw = pd.read_csv(file_path)
  cols = list(df_raw.columns)

  ana_c = next(
      (
          c
          for c in cols
          if any(
              k in c.lower()
              for k in [
                  "analyte",
                  "biomarker",
                  "target",
                  "factor",
                  "cytokine",
                  "assay",
                  "parameter",
                  "test",
              ]
          )
      ),
      cols[0],
  )
  sub_candidates = [c for c in cols if c != ana_c]
  sub_c = next(
      (
          c
          for c in sub_candidates
          if c.lower().strip()
          in [
              "subject_id",
              "subject",
              "subject id",
              "id",
              "sample_id",
              "participant",
              "astronaut",
          ]
      ),
      sub_candidates[0],
  )
  tp_candidates = [c for c in sub_candidates if c != sub_c]
  tp_c = next(
      (
          c
          for c in tp_candidates
          if any(
              k in c.lower()
              for k in ["time", "point", "tp", "visit", "stage", "phase"]
          )
      ),
      tp_candidates[0],
  )
  val_candidates = [c for c in tp_candidates if c != tp_c]
  val_c = next(
      (
          c
          for c in val_candidates
          if any(
              k in c.lower()
              for k in ["val", "conc", "res", "result", "amount", "level"]
          )
      ),
      val_candidates[0],
  )
  unit_c = next((c for c in cols if "unit" in c.lower()), None)

  raw_val_str = df_raw[val_c].astype(str).str.strip()
  return pd.DataFrame({
      "Subject_ID": df_raw[sub_c].astype(str).str.strip(),
      "Timepoint": df_raw[tp_c].astype(str).str.strip().str.upper(),
      "Analyte": df_raw[ana_c].astype(str).str.strip(),
      "Value": pd.to_numeric(
          raw_val_str.str.replace(r"[^\d.-]", "", regex=True), errors="coerce"
      ),
      "Censored": raw_val_str.str.contains(r"[<>]", regex=True),
      "Unit": df_raw[unit_c].astype(str).str.strip() if unit_c else "",
  })


@st.cache_data
def compute_discrete_anova(file_path):
  df = parse_panel_csv(file_path).dropna(
      subset=["Analyte", "Subject_ID", "Timepoint", "Value"]
  )
  rows = []
  for analyte, grp in df.groupby("Analyte"):
    if grp["Timepoint"].nunique() > 1 and len(grp) > 2:
      model = ols("Value ~ C(Timepoint)", data=grp).fit()
      tbl = sm.stats.anova_lm(model, typ=2)
      f_stat = tbl.loc["C(Timepoint)", "F"]
      p_val = tbl.loc["C(Timepoint)", "PR(>F)"]
      ss_eff = tbl.loc["C(Timepoint)", "sum_sq"]
      ss_tot = ss_eff + tbl.loc["Residual", "sum_sq"]
      eta_sq = ss_eff / ss_tot if ss_tot > 0 else np.nan
      rows.append({
          "Analyte": analyte,
          "N_Obs": len(grp),
          "Timepoints": grp["Timepoint"].nunique(),
          "F_Stat": round(float(f_stat), 4),
          "P_Val": float(p_val),
          "Eta_Sq": round(float(eta_sq), 3),
          "Significant (p < 0.05)": bool(p_val < 0.05),
      })
  return pd.DataFrame(rows).sort_values("P_Val").reset_index(drop=True)


@st.cache_data
def run_cross_cohort_pipeline(cmp_path, ath_path):
  df_ext = pd.read_excel(ath_path, sheet_name="Metabolomics data")
  met_names = df_ext.iloc[:, 1].astype(str).str.strip().str.upper()

  def get_ext_row(keywords, fallback_idx):
    matches = df_ext.index[met_names.isin(keywords)].tolist()
    idx = matches[0] if matches else fallback_idx
    return pd.to_numeric(df_ext.iloc[idx, 13:], errors="coerce")

  df_athletes = pd.DataFrame({
      "Sport": df_ext.iloc[1, 13:].values,
      "GLUCOSE": get_ext_row(["GLUCOSE"], 414),
      "CREATININE": get_ext_row(["CREATININE"], 335),
      "BUN": get_ext_row(["UREA", "BUN"], 776),
      "BILIRUBIN": get_ext_row(["BILIRUBIN", "BILIRUBIN (Z,Z)"], 299),
  }).dropna(subset=["Sport"] + SHARED_FEATURES)
  df_athletes["Sport"] = df_athletes["Sport"].astype(str).str.strip().str.upper()

  df_ath_z = pd.DataFrame(
      StandardScaler().fit_transform(df_athletes[SHARED_FEATURES]),
      columns=SHARED_FEATURES,
  )
  df_ath_z["Cohort"] = "Athlete"
  df_ath_z["Label"] = df_athletes["Sport"].values

  df_cmp = pd.read_csv(cmp_path)
  df_cmp["ANALYTE"] = df_cmp["ANALYTE"].replace(
      {"UREA NITROGEN (BUN)": "BUN", "BILIRUBIN; TOTAL": "BILIRUBIN"}
  )
  cmp_piv = (
      df_cmp.pivot_table(
          index=["SUBJECT_ID", "timepoint"], columns="ANALYTE", values="VALUE"
      )
      .reset_index()
      .dropna(subset=SHARED_FEATURES)
  )

  df_astro_z = pd.DataFrame(
      StandardScaler().fit_transform(cmp_piv[SHARED_FEATURES]),
      columns=SHARED_FEATURES,
  )
  df_astro_z["Cohort"] = "Inspiration4"
  df_astro_z["Label"] = cmp_piv["timepoint"].astype(str).str.upper().values
  df_astro_z["Subject_ID"] = cmp_piv["SUBJECT_ID"].astype(str).values

  df_combined = pd.concat([df_ath_z, df_astro_z], ignore_index=True)
  pca = PCA(n_components=2, random_state=42)
  df_combined[["PC1", "PC2"]] = pca.fit_transform(df_combined[SHARED_FEATURES])
  kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
  df_combined["Cluster"] = kmeans.fit_predict(df_combined[["PC1", "PC2"]])

  sport_centroids = (
      df_combined[df_combined["Cohort"] == "Athlete"]
      .groupby("Label")[["PC1", "PC2"]]
      .mean()
  )
  sport_counts = (
      df_combined[df_combined["Cohort"] == "Athlete"]
      .groupby("Label")
      .size()
      .rename("Athlete_N")
  )
  astro_centroids = (
      df_combined[df_combined["Cohort"] == "Inspiration4"]
      .groupby("Label")[["PC1", "PC2"]]
      .mean()
