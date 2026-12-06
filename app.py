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

# CSS layout optimization for 1080p display viewing without vertical scrolling
st.markdown(
    """
    <style>
        .block-container { padding-top: 0.9rem !important; padding-bottom: 0.5rem !important; }
        h1 { font-size: 1.55rem !important; padding-bottom: 0.2rem !important; margin-bottom: 0.2rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.25rem !important; }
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
# Cached Data Loaders & Analytical Pipeline Functions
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
  df = pd.DataFrame({
      "Subject_ID": df_raw[sub_c].astype(str).str.strip(),
      "Timepoint": df_raw[tp_c].astype(str).str.strip().str.upper(),
      "Analyte": df_raw[ana_c].astype(str).str.strip(),
      "Value": pd.to_numeric(
          raw_val_str.str.replace(r"[^\d.-]", "", regex=True), errors="coerce"
      ),
      "Censored": raw_val_str.str.contains(r"[<>]", regex=True),
      "Unit": df_raw[unit_c].astype(str).str.strip() if unit_c else "",
  })
  return df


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
  # 1. External Athlete Cohort (N=150 complete across 4 shared markers)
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

  # 2. Inspiration4 CMP Cohort (N=4 astronauts across 7 timepoints)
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

  # 3. Joint 2D PCA & K-Means (k=3)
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
  )

  return (
      df_combined,
      pca,
      sport_centroids,
      sport_counts,
      astro_centroids,
  )


# ---------------------------------------------------------------------------
# Header & File Validation
# ---------------------------------------------------------------------------
st.title(
    "Inspiration4 Physiological Stress Profiling: Longitudinal Spaceflight vs."
    " Elite Athletics"
)

missing = [f for f in FILES.values() if not os.path.exists(f)]
if missing:
  st.error(f"Missing required dataset(s) in working directory: {missing}")
  st.stop()

cmp_anova = compute_discrete_anova(FILES["CMP"])
eve_anova = compute_discrete_anova(FILES["EVE"])
(
    df_combined,
    pca,
    sport_centroids,
    sport_counts,
    astro_centroids,
) = run_cross_cohort_pipeline(FILES["CMP"], FILES["ATH"])

tab1, tab2, tab3 = st.tabs([
    "1. Longitudinal Spaceflight Profiles",
    "2. Discrete Timepoint ANOVA",
    "3. Cross-Cohort Stress Comparison (PCA & Z-Scores)",
])

# ===========================================================================
# TAB 1: LONGITUDINAL SPACEFLIGHT PROFILES
# ===========================================================================
with tab1:
  c_ctrl, c_viz = st.columns([1, 3.3], gap="medium")

  with c_ctrl:
    dataset_label = st.selectbox(
        "Clinical / Immune Panel",
        [
            "Comprehensive Metabolic Panel (CMP)",
            "Multiplex Serum Immune (Eve Panel)",
        ],
    )
    active_file = (
        FILES["CMP"] if "CMP" in dataset_label else FILES["EVE"]
    )
    active_anova = cmp_anova if "CMP" in dataset_label else eve_anova
    df_panel = parse_panel_csv(active_file)

    sig_hits = active_anova[active_anova["P_Val"] < 0.05]["Analyte"].tolist()
    analytes = sorted(df_panel["Analyte"].dropna().unique())

    if sig_hits:
      preset = st.radio(
          "Significant ANOVA Hits (p < 0.05)",
          options=["Custom Selection"] + sig_hits,
          index=1,
          horizontal=False,
      )
    else:
      preset = "Custom Selection"

    default_analyte = (
        preset
        if preset != "Custom Selection"
        else ("GLUCOSE" if "GLUCOSE" in analytes else analytes[0])
    )
    default_idx = analytes.index(default_analyte) if default_analyte in analytes else 0
    target_analyte = st.selectbox(
        "All Panel Analytes", analytes, index=default_idx
    )

    include_194 = st.checkbox(
        "Extend Recovery Horizon to R+194 (197d)", value=False
    )
    tp_map = TIMEPOINT_DAYS_194 if include_194 else TIMEPOINT_DAYS_82
    x_upper = 205 if include_194 else 90

  with c_viz:
    df_sub = df_panel[df_panel["Analyte"] == target_analyte].copy()
    df_sub["Days"] = df_sub["Timepoint"].map(tp_map)
    df_clean = df_sub.dropna(subset=["Subject_ID", "Days", "Value"]).copy()

    if df_clean.empty:
      st.warning(f"No valid longitudinal observations found for {target_analyte}.")
    else:
      df_clean["Days"] = df_clean["Days"].astype(int)
      unit_vals = [u for u in df_clean["Unit"].unique() if u and u != "nan"]
      unit_str = unit_vals[0] if unit_vals else "Level"

      # Top KPI Strip
      pre_med = df_clean[df_clean["Days"] < 0]["Value"].median()
      r1_med = df_clean[df_clean["Timepoint"] == "R+1"]["Value"].median()
      last_tp = "R+194" if (include_194 and "R+194" in df_clean["Timepoint"].values) else "R+82"
      rec_med = df_clean[df_clean["Timepoint"] == last_tp]["Value"].median()
      anova_row = active_anova[active_anova["Analyte"] == target_analyte]
      p_str = (
          f"{anova_row['P_Val'].iloc[0]:.4f}"
          if not anova_row.empty
          else "N/A"
      )
      delta_r1 = (
          ((r1_med - pre_med) / pre_med * 100)
          if pd.notna(pre_med) and pre_med != 0 and pd.notna(r1_med)
          else np.nan
      )

      m1, m2, m3, m4 = st.columns(4)
      m1.metric("Pre-Flight Median (L-)", f"{pre_med:.2f} {unit_str}")
      m2.metric(
          "Post-Landing (R+1)",
          f"{r1_med:.2f} {unit_str}" if pd.notna(r1_med) else "N/A",
          delta=f"{delta_r1:+.1f}% vs Pre" if pd.notna(delta_r1) else None,
      )
      m3.metric(
          f"Recovery ({last_tp})",
          f"{rec_med:.2f} {unit_str}" if pd.notna(rec_med) else "N/A",
      )
      m4.metric("Discrete ANOVA p-value", p_str)

      summary_df = (
          df_clean.groupby("Days")["Value"]
          .agg(
              median="median",
              q25=lambda x: np.percentile(x, 25),
              q75=lambda x: np.percentile(x, 75),
          )
          .reset_index()
      )

      fig, (ax1, ax2) = plt.subplots(
          2,
          1,
          figsize=(11, 4.35),
          sharex=True,
          gridspec_kw={"height_ratios": [2.1, 1]},
      )
      fig.subplots_adjust(hspace=0.08)

      for ax in (ax1, ax2):
        ax.axvspan(-100, 0, color="#e8f0fe", alpha=0.6, zorder=0)
        ax.axvspan(0, 3, color="#fce8e6", alpha=0.9, zorder=0)
        ax.axvspan(3, x_upper, color="#e6f4ea", alpha=0.6, zorder=0)
        ax.axvline(0, color="#d32f2f", linestyle="--", linewidth=1.4, zorder=1)
        ax.axvline(3, color="#1976d2", linestyle="--", linewidth=1.4, zorder=1)

      ax1.fill_between(
          summary_df["Days"],
          summary_df["q25"],
          summary_df["q75"],
          color="#bdbdbd",
          alpha=0.45,
          label="IQR (25th–75th)",
          zorder=2,
      )
      ax1.plot(
          summary_df["Days"],
          summary_df["median"],
          color="#212121",
          linewidth=2.4,
          label="Group Median",
          zorder=3,
      )

      subjects = sorted(df_clean["Subject_ID"].unique())
      palette = sns.color_palette("Set2", len(subjects))
      for idx, sub in enumerate(subjects):
        sub_data = df_clean[df_clean["Subject_ID"] == sub].sort_values("Days")
        ax1.plot(
            sub_data["Days"],
            sub_data["Value"],
            marker="o",
            linewidth=1.5,
            color=palette[idx],
            label=f"Subject {sub}",
            zorder=4,
        )

      unique_days = sorted(df_clean["Days"].unique())
      box_width = 9 if include_194 else 6
      for day in unique_days:
        vals = df_clean[df_clean["Days"] == day]["Value"]
        ax2.boxplot(
            vals,
            positions=[day],
            widths=box_width,
            patch_artist=True,
            boxprops=dict(facecolor="#e0e0e0", zorder=2),
            medianprops=dict(color="black", zorder=3),
        )

      rev_tp = {v: k for k, v in tp_map.items()}
      ax2.set_xticks(unique_days)
      ax2.set_xticklabels(
          [f"{rev_tp.get(d, '')}\n({d}d)" for d in unique_days], fontsize=8.5
      )
      ax2.set_xlim(-100, x_upper)

      ax1.set_ylabel(f"{target_analyte} ({unit_str})", fontsize=9.5, fontweight="bold")
      ax2.set_ylabel("Dist.", fontsize=9.5, fontweight="bold")
      ax2.set_xlabel(
          "Mission Timepoint (Days Relative to Launch)",
          fontsize=9.5,
          fontweight="bold",
      )
      ax1.set_title(
          f"Inspiration4 Crew (N=4): Longitudinal {target_analyte} Trajectory",
          fontsize=11,
          fontweight="bold",
          pad=8,
      )
      ax1.legend(
          loc="upper left",
          bbox_to_anchor=(1.01, 1.0),
          frameon=True,
          fontsize=8,
          title="Legend",
          title_fontsize=8.5,
      )
      ax1.grid(True, linestyle=":", alpha=0.6, zorder=0)
      ax2.grid(True, linestyle=":", alpha=0.6, zorder=0)

      st.pyplot(fig, use_container_width=True)
      plt.close(fig)

      if df_clean["Censored"].any():
        st.caption(
            "Note: One or more readings for this analyte included limit-of-detection"
            " qualifiers (< or >) and were parsed at boundary values."
        )

# ===========================================================================
# TAB 2: DISCRETE TIMEPOINT ANOVA
# ===========================================================================
with tab2:
  col_a1, col_a2 = st.columns([1.2, 1], gap="medium")

  with col_a1:
    panel_choice = st.radio(
        "Select Panel for ANOVA Ranking",
        ["Comprehensive Metabolic Panel (CMP)", "Multiplex Serum Immune (Eve Panel)"],
        horizontal=True,
    )
    df_aov = cmp_anova if "CMP" in panel_choice else eve_anova
    top_n = df_aov.head(12).copy()
    top_n["NegLog10P"] = -np.log10(np.clip(top_n["P_Val"], 1e-12, 1.0))
    top_n = top_n.iloc[::-1]

    fig_aov, ax_aov = plt.subplots(figsize=(6.8, 4.3))
    colors = [
        "#d32f2f" if p < 0.05 else "#90a4ae" for p in top_n["P_Val"]
    ]
    ax_aov.barh(top_n["Analyte"], top_n["NegLog10P"], color=colors, edgecolor="none")
    ax_aov.axvline(
        -np.log10(0.05),
        color="#212121",
        linestyle="--",
        linewidth=1.3,
        label="Significance Threshold (p = 0.05)",
    )
    ax_aov.set_xlabel("-log10(p-value) across Discrete Timepoints", fontweight="bold")
    ax_aov.set_title(
        f"Top Ranked Timepoint Shifts ({panel_choice.split('(')[-1].replace(')', '')})",
        fontweight="bold",
    )
    ax_aov.legend(loc="lower right", fontsize=8.5)
    ax_aov.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_aov, use_container_width=True)
    plt.close(fig_aov)

  with col_a2:
    st.markdown("**Discrete Timepoint OLS ANOVA Summary Table**")
    only_sig = st.checkbox("Show only significant analytes (p < 0.05)", value=False)
    disp_df = df_aov[df_aov["P_Val"] < 0.05] if only_sig else df_aov
    st.dataframe(
        disp_df[["Analyte", "F_Stat", "P_Val", "Eta_Sq", "Significant (p < 0.05)"]],
        use_container_width=True,
        height=395,
        hide_index=True,
    )

# ===========================================================================
# TAB 3: CROSS-COHORT STRESS COMPARISON (PCA & Z-SCORES)
# ===========================================================================
with tab3:
  ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.2, 1.1, 1.1, 1.2])
  with ctrl_c1:
    focus_tp = st.selectbox(
        "Inspiration4 Reference Timepoint",
        ["R+1", "L-92", "L-44", "L-3", "R+45", "R+82", "R+194"],
        index=0,
    )
  with ctrl_c2:
    top_k_sports = st.slider("Nearest Sports to Highlight", 3, 10, 5)
  with ctrl_c3:
    show_kmeans = st.checkbox("Color Athletes by K-Means (k=3)", value=False)
  with ctrl_c4:
    show_all_astro = st.checkbox("Show All Mission Timepoints", value=False)

  target_astro_vec = astro_centroids.loc[[focus_tp], ["PC1", "PC2"]]
  dist_series = pd.Series(
      cdist(target_astro_vec.values, sport_centroids.values)[0],
      index=sport_centroids.index,
      name="Euclidean_Dist",
  ).sort_values()

  nearest_sports = dist_series.head(top_k_sports).index.tolist()

  p_left, p_right = st.columns([1.35, 1], gap="medium")

  with p_left:
    fig_pca, ax_pca = plt.subplots(figsize=(7.6, 4.45))
    ath_sub = df_combined[df_combined["Cohort"] == "Athlete"]

    if show_kmeans:
      k_palette = ["#90caf9", "#a5d6a7", "#ffe082"]
      for cid in sorted(ath_sub["Cluster"].unique()):
        c_sub = ath_sub[ath_sub["Cluster"] == cid]
        ax_pca.scatter(
            c_sub["PC1"],
            c_sub["PC2"],
            c=k_palette[cid % 3],
            alpha=0.55,
            s=32,
            label=f"K-Means Cluster {cid + 1}",
            zorder=1,
        )
    else:
      ax_pca.scatter(
          ath_sub["PC1"],
          ath_sub["PC2"],
          c="#cfd8dc",
          alpha=0.6,
          s=32,
          label="Elite Athletes (N=150)",
          zorder=1,
      )

    # Highlight nearest sport centroids with non-overlapping offsets (zorder=10)
    custom_offsets = {
        "CANOE_SPRINT": (-88, 8),
        "FOOTBALL": (12, 12),
        "CYCLING": (-18, 16),
        "RACING": (-55, -14),
        "ATHLETICS": (14, -8),
    }
    sport_colors = sns.color_palette("tab10", len(nearest_sports))
    for i, sp in enumerate(nearest_sports):
      cx, cy = sport_centroids.loc[sp, ["PC1", "PC2"]]
      ax_pca.scatter(
          cx,
          cy,
          marker="^",
          s=115,
          color=sport_colors[i],
          edgecolor="black",
          linewidth=0.9,
          zorder=5,
      )
      ox, oy = custom_offsets.get(sp, (10, 8 if i % 2 == 0 else -12))
      ax_pca.annotate(
          f"{sp} (d={dist_series[sp]:.2f})",
          (cx, cy),
          xytext=(ox, oy),
          textcoords="offset points",
          fontsize=8,
          fontweight="bold",
          zorder=10,
          bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#b0bec5", alpha=0.88),
          arrowprops=dict(arrowstyle="-", color="#607d8b", lw=0.75, zorder=9),
      )

    if show_all_astro:
      for tp_lbl, row in astro_centroids.iterrows():
        if tp_lbl == focus_tp:
          continue
        ax_pca.scatter(
            row["PC1"],
            row["PC2"],
            color="#ff8a80",
            s=75,
            marker="D",
            edgecolor="black",
            alpha=0.8,
            zorder=4,
        )
        ax_pca.annotate(
            tp_lbl,
            (row["PC1"], row["PC2"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7.5,
            color="#b71c1c",
            zorder=8,
        )

    rx, ry = target_astro_vec.iloc[0][["PC1", "PC2"]]
    ax_pca.scatter(
        rx,
        ry,
        color="#d62728",
        s=165,
        marker="o",
        edgecolor="black",
        linewidth=1.1,
        zorder=6,
        label=f"Inspiration4 ({focus_tp})",
    )
    ax_pca.annotate(
        f"Inspiration4 {focus_tp}",
        (rx, ry),
        xytext=(14, -15),
        textcoords="offset points",
        color="#d62728",
        fontsize=9.5,
        fontweight="bold",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.18", fc="#fff5f5", ec="#d62728", alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.9, zorder=9),
    )

    ax_pca.axhline(0, color="black", linestyle=":", linewidth=0.8, zorder=0)
    ax_pca.axvline(0, color="black", linestyle=":", linewidth=0.8, zorder=0)
    ax_pca.set_title(
        f"Unified PCA Space: Inspiration4 {focus_tp} vs. Top {top_k_sports} Nearest"
        " Sports",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_pca.set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0]:.1%} Variance)",
        fontweight="bold",
    )
    ax_pca.set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1]:.1%} Variance)",
        fontweight="bold",
    )
    ax_pca.legend(loc="upper left", fontsize=8, frameon=True)
    ax_pca.grid(True, linestyle=":", alpha=0.45)
    plt.tight_layout()
    st.pyplot(fig_pca, use_container_width=True)
    plt.close(fig_pca)

  with p_right:
    # Standardized Z-Score Fingerprint comparison (Inspiration4 focus_tp vs Top 3 Sports)
    top3 = nearest_sports[:3]
    z_astro = (
        df_combined[
            (df_combined["Cohort"] == "Inspiration4")
            & (df_combined["Label"] == focus_tp)
        ][SHARED_FEATURES]
        .mean()
        .rename(f"Inspiration4 ({focus_tp})")
    )
    z_sports = [
        df_combined[
            (df_combined["Cohort"] == "Athlete") & (df_combined["Label"] == sp)
        ][SHARED_FEATURES]
        .mean()
        .rename(sp)
        for sp in top3
    ]
    z_comp = pd.concat([z_astro] + z_sports, axis=1)

    fig_z, ax_z = plt.subplots(figsize=(5.6, 2.55))
    z_comp.plot(
        kind="bar",
        ax=ax_z,
        color=["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"][: len(z_comp.columns)],
        edgecolor="black",
        linewidth=0.5,
        width=0.78,
    )
    ax_z.axhline(0, color="black", linewidth=0.9)
    ax_z.set_ylabel("Mean Z-Score", fontsize=8.5, fontweight="bold")
    ax_z.set_title(
        f"Biomarker Z-Score Profile: {focus_tp} vs. Top 3 Nearest Sports",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_z.tick_params(axis="x", rotation=0, labelsize=8.5)
    ax_z.legend(fontsize=7.5, ncol=2, frameon=True)
    ax_z.grid(True, axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig_z, use_container_width=True)
    plt.close(fig_z)

    # Euclidean Distance Ranking Table
    rank_df = pd.DataFrame({
        "Rank": range(1, top_k_sports + 1),
        "Sport Cohort": nearest_sports,
        "Athletes (N)": [int(sport_counts[sp]) for sp in nearest_sports],
        "PC Distance": [round(float(dist_series[sp]), 3) for sp in nearest_sports],
    })
    st.dataframe(rank_df, use_container_width=True, height=195, hide_index=True)
