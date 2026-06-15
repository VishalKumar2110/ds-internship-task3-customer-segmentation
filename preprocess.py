"""
preprocess.py  -  Customer Segmentation
=========================================
Handles:
  * Loading the customer CSV dataset
  * Data cleaning & outlier clipping
  * Exploratory data analysis (EDA) plots
  * Label encoding of categorical columns
  * Feature scaling with StandardScaler
  * Dimensionality reduction via PCA (for 2D visualization)

Usage (standalone):
    python preprocess.py

Usage (as module):
    from preprocess import load_and_preprocess, run_eda
    result = load_and_preprocess("customer_data.csv")
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA


# ──────────────────────────────────────────────────────────────
# SECTION 1  LOAD DATA
# ──────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load customer CSV into a DataFrame and validate required columns.
    Expected columns: age, income, spend, freq, recency, clv
    Optional columns: gender, region, channel, category, CustomerID
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    df = pd.read_csv(filepath)

    required = {"age", "income", "spend", "freq", "recency", "clv"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    print(f"[load_data]  Loaded {df.shape[0]} customers x {df.shape[1]} features")
    print(f"             Columns : {list(df.columns)}")
    return df


# ──────────────────────────────────────────────────────────────
# SECTION 2  EXPLORATORY DATA ANALYSIS
# ──────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, save_path: str = "eda_plots.png") -> None:
    """
    Generate and save a 4x3 EDA chart panel:
      Row 1-2 : Numeric feature distributions (6 histograms)
      Row 3   : Correlation heatmap + two scatter plots
      Row 4   : Three categorical bar charts
    """
    print("\n[run_eda]  Generating EDA plots ...")

    numeric_cols = ["age", "income", "spend", "freq", "recency", "clv"]
    cat_cols     = ["gender", "region", "channel"]

    fig = plt.figure(figsize=(20, 18))
    fig.suptitle("Customer Dataset  -  Exploratory Data Analysis",
                 fontsize=17, fontweight="bold", y=1.01)

    # Row 1-2: Numeric distributions
    palette = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    for i, (col, color) in enumerate(zip(numeric_cols, palette)):
        ax = fig.add_subplot(4, 3, i + 1)
        ax.hist(df[col].dropna(), bins=35, color=color,
                edgecolor="white", alpha=0.85)
        mean_val = df[col].mean()
        ax.axvline(mean_val, color="black", linestyle="--",
                   linewidth=1.5, label=f"Mean: {mean_val:,.0f}")
        ax.set_title(f"{col.title()} Distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    # Row 3: Correlation heatmap
    ax_corr = fig.add_subplot(4, 3, 7)
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax_corr, mask=mask, linewidths=0.5,
                annot_kws={"size": 8}, vmin=-1, vmax=1)
    ax_corr.set_title("Feature Correlation Matrix")

    # Spend vs CLV coloured by freq
    ax_sc = fig.add_subplot(4, 3, 8)
    sc = ax_sc.scatter(df["spend"], df["clv"], c=df["freq"],
                       cmap="viridis", alpha=0.5, s=18, edgecolors="none")
    plt.colorbar(sc, ax=ax_sc, label="Purchase Frequency")
    ax_sc.set_title("Spend vs CLV  (coloured by Frequency)")
    ax_sc.set_xlabel("Monthly Spend ($)")
    ax_sc.set_ylabel("Customer Lifetime Value ($)")

    # Recency vs Frequency coloured by spend
    ax_rf = fig.add_subplot(4, 3, 9)
    sc2 = ax_rf.scatter(df["recency"], df["freq"], c=df["spend"],
                        cmap="plasma", alpha=0.5, s=18, edgecolors="none")
    plt.colorbar(sc2, ax=ax_rf, label="Monthly Spend ($)")
    ax_rf.set_title("Recency vs Frequency  (coloured by Spend)")
    ax_rf.set_xlabel("Days Since Last Purchase")
    ax_rf.set_ylabel("Purchase Frequency")

    # Row 4: Categorical bar charts
    cat_palette = sns.color_palette("Set2", 6)
    for i, (col, pos) in enumerate(zip(cat_cols, [10, 11, 12])):
        if col not in df.columns:
            continue
        ax = fig.add_subplot(4, 3, pos)
        counts = df[col].value_counts()
        bars = ax.bar(counts.index, counts.values,
                      color=cat_palette[:len(counts)],
                      edgecolor="black", linewidth=0.5)
        ax.set_title(f"Customers by {col.title()}")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=20)
        for bar_item, val in zip(bars, counts.values):
            ax.text(bar_item.get_x() + bar_item.get_width() / 2,
                    bar_item.get_height() + 3, str(val),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[run_eda]  EDA plots saved  -->  {save_path}")

    # Console summary
    print("\n  -- Dataset Summary --")
    print(f"  Total customers  : {len(df)}")
    print(f"  Age range        : {df['age'].min()} - {df['age'].max()}  "
          f"(avg {df['age'].mean():.1f})")
    print(f"  Income range     : ${df['income'].min():,.0f} - ${df['income'].max():,.0f}  "
          f"(avg ${df['income'].mean():,.0f})")
    print(f"  Avg monthly spend: ${df['spend'].mean():.2f}")
    print(f"  Avg CLV          : ${df['clv'].mean():.2f}")
    print(f"  Avg recency      : {df['recency'].mean():.1f} days")
    print(f"  Missing values   : {df.isnull().sum().sum()}")


# ──────────────────────────────────────────────────────────────
# SECTION 3  CLEANING AND ENCODING
# ──────────────────────────────────────────────────────────────

NUMERIC_FEATURES   = ["age", "income", "spend", "freq", "recency", "clv"]
CATEGORIC_FEATURES = ["gender", "region", "channel", "category"]


def clean_and_encode(df: pd.DataFrame) -> tuple:
    """
    Clean and encode the raw customer DataFrame.

    Steps:
      1. Drop CustomerID column (identifier, not a feature)
      2. Clip extreme outliers to [1st, 99th] percentile
      3. Label-encode all categorical columns
      4. Fill any remaining NaN with column median

    Returns
    -------
    df_encoded : pd.DataFrame   (all numeric, ready for scaling)
    encoders   : dict           (fitted LabelEncoder per categorical column)
    """
    df = df.copy()

    # Drop ID
    if "CustomerID" in df.columns:
        df.drop(columns=["CustomerID"], inplace=True)

    # Clip numeric outliers
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            lo = df[col].quantile(0.01)
            hi = df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # Label encode categoricals
    encoders = {}
    for col in CATEGORIC_FEATURES:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # Fill any residual NaN
    df.fillna(df.median(numeric_only=True), inplace=True)

    print(f"\n[clean_and_encode]  {df.shape[0]} rows, {df.shape[1]} features after encoding")
    return df, encoders


# ──────────────────────────────────────────────────────────────
# SECTION 4  SCALING AND PCA
# ──────────────────────────────────────────────────────────────

def scale_and_reduce(df_encoded: pd.DataFrame,
                     n_components_pca: int = 2) -> tuple:
    """
    Standardize features then apply PCA for 2D visualization.

    Note: Scaler is fitted on the full dataset here (unsupervised task,
    no train/test concept for clustering preprocessing).

    Returns
    -------
    X_scaled     : np.ndarray  (StandardScaler output, input to KMeans)
    X_pca        : np.ndarray  (2D PCA projection for scatter plots)
    scaler       : fitted StandardScaler
    pca          : fitted PCA object
    feature_cols : list of column names used
    """
    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORIC_FEATURES
                    if c in df_encoded.columns]

    X = df_encoded[feature_cols].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca    = PCA(n_components=n_components_pca, random_state=42)
    X_pca  = pca.fit_transform(X_scaled)

    var_exp = pca.explained_variance_ratio_
    print(f"\n[scale_and_reduce]  PCA variance explained: "
          f"PC1={var_exp[0]:.3f}  PC2={var_exp[1]:.3f}  "
          f"(total={sum(var_exp):.3f})")

    return X_scaled, X_pca, scaler, pca, feature_cols


# ──────────────────────────────────────────────────────────────
# SECTION 5  MAIN ENTRY POINT
# ──────────────────────────────────────────────────────────────

def load_and_preprocess(filepath: str,
                        eda: bool = False,
                        eda_save_path: str = "eda_plots.png") -> dict:
    """
    Full pipeline: load -> optional EDA -> clean/encode -> scale -> PCA.
    Returns a single dict consumed by cluster_model.py
    """
    df_raw = load_data(filepath)

    if eda:
        run_eda(df_raw, save_path=eda_save_path)

    df_encoded, encoders = clean_and_encode(df_raw.copy())

    X_scaled, X_pca, scaler, pca, feature_cols = scale_and_reduce(df_encoded)

    return {
        "df_raw"      : df_raw,
        "df_encoded"  : df_encoded,
        "X_scaled"    : X_scaled,
        "X_pca"       : X_pca,
        "scaler"      : scaler,
        "pca"         : pca,
        "encoders"    : encoders,
        "feature_cols": feature_cols,
    }


# ──────────────────────────────────────────────────────────────
# STANDALONE RUN
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 58)
    print("  preprocess.py  -  Customer Segmentation Preprocessing")
    print("=" * 58)

    result = load_and_preprocess(
        filepath="customer_data.csv",
        eda=True,
        eda_save_path="eda_plots.png"
    )

    print("\n  Features used for clustering:")
    for i, col in enumerate(result["feature_cols"], 1):
        print(f"    {i:2}. {col}")

    print("\n  Scaled data sample (first 3 rows):")
    sample = pd.DataFrame(result["X_scaled"][:3],
                          columns=result["feature_cols"])
    print(sample.round(3).to_string())

    print("\n  Preprocessing complete. EDA chart saved to eda_plots.png")
