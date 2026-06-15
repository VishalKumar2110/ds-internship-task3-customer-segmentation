"""
cluster_model.py  -  Customer Segmentation
============================================
Handles:
  * Elbow method  ->  optimal K selection
  * Silhouette analysis  ->  cluster quality score
  * KMeans clustering   ->  primary segmentation model
  * DBSCAN clustering   ->  density-based alternative
  * Agglomerative (Hierarchical) clustering  ->  third approach
  * Full visualization dashboard:
        Elbow + Silhouette curves
        PCA 2D scatter by segment
        Radar / spider chart per segment
        Segment size bar chart
        Heatmap of segment profiles
        Pairplot of key features
  * Segment profiling  ->  descriptive stats per cluster
  * Business interpretation of each segment

Usage (standalone):
    python cluster_model.py

Usage (as module):
    from cluster_model import run_clustering, profile_segments
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.cluster    import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics    import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# Import our preprocessing module
from preprocess import load_and_preprocess


# ──────────────────────────────────────────────────────────────
# SECTION 1  OPTIMAL K SELECTION
# ──────────────────────────────────────────────────────────────

def find_optimal_k(X_scaled: np.ndarray,
                   k_range: range = range(2, 11)) -> dict:
    """
    Compute Elbow (inertia) and Silhouette scores across a range of K values.
    Returns dicts with scores for plotting and selecting the best K.
    """
    print("\n[find_optimal_k]  Computing Elbow + Silhouette scores ...")
    print("  " + "-" * 40)

    inertias   = {}
    silhouettes = {}

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = km.fit_predict(X_scaled)
        inertias[k]    = km.inertia_
        silhouettes[k] = silhouette_score(X_scaled, labels)
        print(f"  K={k}   Inertia={inertias[k]:>10.2f}   "
              f"Silhouette={silhouettes[k]:.4f}")

    best_k = max(silhouettes, key=silhouettes.get)
    print(f"\n  Best K by Silhouette score : K = {best_k}")
    return {"inertias": inertias, "silhouettes": silhouettes, "best_k": best_k}


# ──────────────────────────────────────────────────────────────
# SECTION 2  RUN CLUSTERING MODELS
# ──────────────────────────────────────────────────────────────

def run_clustering(X_scaled: np.ndarray, best_k: int) -> dict:
    """
    Fit three clustering algorithms with the optimal K.

    Models
    ------
    KMeans              - partitional, minimizes within-cluster variance
    Agglomerative       - hierarchical, bottom-up linkage
    DBSCAN              - density-based, finds arbitrary shaped clusters
                          (K is not required; noise points labelled -1)

    Returns dict with labels + metrics for each model.
    """
    print(f"\n[run_clustering]  Fitting 3 models with K={best_k}")
    print("  " + "-" * 50)

    results = {}

    # KMeans
    km = KMeans(n_clusters=best_k, random_state=42,
                n_init=10, max_iter=300)
    km_labels = km.fit_predict(X_scaled)
    results["KMeans"] = {
        "model" : km,
        "labels": km_labels,
        "centers": km.cluster_centers_,
    }

    # Agglomerative Clustering
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)
    results["Agglomerative"] = {
        "model" : agg,
        "labels": agg_labels,
        "centers": None,
    }

    # DBSCAN (auto epsilon via nearest-neighbour heuristic)
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=5).fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    eps = np.percentile(np.sort(distances[:, -1]), 90)
    dbs = DBSCAN(eps=eps, min_samples=10)
    dbs_labels = dbs.fit_predict(X_scaled)
    results["DBSCAN"] = {
        "model"    : dbs,
        "labels"   : dbs_labels,
        "centers"  : None,
        "eps_used" : round(eps, 4),
    }

    # Metrics
    print(f"\n  {'Model':<18} {'Clusters':>8} {'Silhouette':>12} "
          f"{'Davies-Bouldin':>16} {'Calinski-H':>12}")
    print("  " + "-" * 70)

    for name, res in results.items():
        labels = res["labels"]
        unique = len(set(labels) - {-1})

        if unique >= 2:
            valid  = labels != -1
            lv, Xv = labels[valid], X_scaled[valid]
            sil = silhouette_score(Xv, lv)
            dbi = davies_bouldin_score(Xv, lv)
            chi = calinski_harabasz_score(Xv, lv)
            res.update({"silhouette": sil, "dbi": dbi, "chi": chi,
                        "n_clusters": unique})
        else:
            res.update({"silhouette": None, "dbi": None,
                        "chi": None, "n_clusters": unique})
            sil = dbi = chi = float("nan")

        noise_pct = (labels == -1).mean() * 100 if -1 in labels else 0.0
        print(f"  {name:<18} {unique:>8}   {sil:>11.4f}   "
              f"{dbi:>15.4f}   {chi:>11.2f}")
        if noise_pct > 0:
            print(f"    (DBSCAN noise points: {noise_pct:.1f}%)")

    return results


# ──────────────────────────────────────────────────────────────
# SECTION 3  SEGMENT PROFILING
# ──────────────────────────────────────────────────────────────

SEGMENT_NAMES = {
    0: "Champions",
    1: "Loyal Customers",
    2: "At-Risk",
    3: "New Customers",
    4: "Hibernating",
}


def profile_segments(df_raw: pd.DataFrame,
                     labels: np.ndarray,
                     feature_cols: list) -> pd.DataFrame:
    """
    Attach KMeans cluster labels to the original raw DataFrame
    and compute descriptive statistics per segment.

    Returns
    -------
    df_profiled : pd.DataFrame with 'Cluster' and 'Segment' columns added
    profile     : pd.DataFrame of per-segment mean stats
    """
    df = df_raw.copy()
    df["Cluster"] = labels
    df["Segment"] = df["Cluster"].map(SEGMENT_NAMES).fillna(
        df["Cluster"].astype(str).apply(lambda x: f"Segment {x}")
    )

    numeric_profile_cols = [c for c in ["age", "income", "spend",
                                         "freq", "recency", "clv"]
                             if c in df.columns]

    profile = df.groupby("Segment")[numeric_profile_cols].mean().round(2)
    profile["Size"]   = df.groupby("Segment").size()
    profile["Size_%"] = (profile["Size"] / len(df) * 100).round(1)

    print("\n[profile_segments]  Segment Profiles")
    print("  " + "=" * 75)
    print(profile.to_string())
    print("  " + "=" * 75)

    return df, profile


# ──────────────────────────────────────────────────────────────
# SECTION 4  VISUALIZATION DASHBOARD
# ──────────────────────────────────────────────────────────────

CLUSTER_PALETTE = ["#e74c3c", "#3498db", "#2ecc71",
                   "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]


def plot_elbow_silhouette(k_metrics: dict,
                          save_path: str = "elbow_silhouette.png") -> None:
    """Plot the Elbow curve and Silhouette score side by side."""
    k_vals = list(k_metrics["inertias"].keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Optimal K Selection", fontsize=14, fontweight="bold")

    # Elbow
    ax1.plot(k_vals, list(k_metrics["inertias"].values()),
             "bo-", linewidth=2, markersize=8)
    ax1.axvline(k_metrics["best_k"], color="red", linestyle="--",
                linewidth=2, label=f"Best K = {k_metrics['best_k']}")
    ax1.set_title("Elbow Method  (Inertia / WCSS)")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Silhouette
    sil_vals = list(k_metrics["silhouettes"].values())
    bar_colors = ["#e74c3c" if k == k_metrics["best_k"]
                  else "#3498db" for k in k_vals]
    ax2.bar(k_vals, sil_vals, color=bar_colors, edgecolor="black",
            linewidth=0.5, alpha=0.85)
    ax2.set_title("Silhouette Score by K  (Higher = Better)")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(True, axis="y", alpha=0.3)

    best_sil = k_metrics["silhouettes"][k_metrics["best_k"]]
    ax2.text(k_metrics["best_k"], best_sil + 0.005,
             f"Best\n{best_sil:.3f}", ha="center", color="red",
             fontweight="bold", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot_elbow_silhouette]  Saved  -->  {save_path}")


def plot_cluster_dashboard(df_profiled: pd.DataFrame,
                           profile: pd.DataFrame,
                           X_pca: np.ndarray,
                           clustering_results: dict,
                           save_path: str = "cluster_dashboard.png") -> None:
    """
    Full 3x3 visualization dashboard:
      [0,0] KMeans PCA scatter
      [0,1] Agglomerative PCA scatter
      [0,2] DBSCAN PCA scatter
      [1,0] Segment size bar chart
      [1,1] Spend vs CLV by segment
      [1,2] Recency vs Frequency by segment
      [2,0] Segment profile heatmap
      [2,1] Box plots - monthly spend per segment
      [2,2] Box plots - CLV per segment
    """
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle("Customer Segmentation  -  Full Dashboard",
                 fontsize=17, fontweight="bold", y=1.01)

    model_names = ["KMeans", "Agglomerative", "DBSCAN"]

    # Row 0: PCA scatter for each model
    for col_idx, model_name in enumerate(model_names):
        ax    = axes[0, col_idx]
        res   = clustering_results[model_name]
        labels = res["labels"]
        unique = sorted(set(labels))
        n_clus  = res["n_clusters"]
        sil_str = f"Sil={res['silhouette']:.3f}" if res["silhouette"] else "N/A"

        for i, lbl in enumerate(unique):
            mask  = labels == lbl
            color = "#aaaaaa" if lbl == -1 else CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
            label_name = "Noise" if lbl == -1 else f"Cluster {lbl}"
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=color, s=20, alpha=0.6,
                       edgecolors="none", label=label_name)

        ax.set_title(f"{model_name}  (K={n_clus}, {sil_str})", fontsize=11)
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.legend(fontsize=7, markerscale=1.5, loc="best")

    # Row 1: Segment size
    ax = axes[1, 0]
    seg_sizes = df_profiled["Segment"].value_counts()
    colors_seg = CLUSTER_PALETTE[:len(seg_sizes)]
    bars = ax.bar(seg_sizes.index, seg_sizes.values,
                  color=colors_seg, edgecolor="black", linewidth=0.5)
    ax.set_title("Segment Sizes")
    ax.set_ylabel("Number of Customers")
    ax.tick_params(axis="x", rotation=20)
    for bar_item, val in zip(bars, seg_sizes.values):
        pct = val / len(df_profiled) * 100
        ax.text(bar_item.get_x() + bar_item.get_width() / 2,
                bar_item.get_height() + 2, f"{val}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Spend vs CLV by KMeans segment
    ax = axes[1, 1]
    for i, seg in enumerate(df_profiled["Segment"].unique()):
        mask = df_profiled["Segment"] == seg
        ax.scatter(df_profiled.loc[mask, "spend"],
                   df_profiled.loc[mask, "clv"],
                   c=CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)],
                   s=22, alpha=0.6, edgecolors="none", label=seg)
    ax.set_title("Monthly Spend vs CLV  (by KMeans Segment)")
    ax.set_xlabel("Monthly Spend ($)")
    ax.set_ylabel("Customer Lifetime Value ($)")
    ax.legend(fontsize=8, loc="upper left")

    # Recency vs Frequency by segment
    ax = axes[1, 2]
    for i, seg in enumerate(df_profiled["Segment"].unique()):
        mask = df_profiled["Segment"] == seg
        ax.scatter(df_profiled.loc[mask, "recency"],
                   df_profiled.loc[mask, "freq"],
                   c=CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)],
                   s=22, alpha=0.6, edgecolors="none", label=seg)
    ax.set_title("Recency vs Frequency  (by KMeans Segment)")
    ax.set_xlabel("Days Since Last Purchase")
    ax.set_ylabel("Purchase Frequency")
    ax.legend(fontsize=8)

    # Row 2: Heatmap of normalized segment means
    ax = axes[2, 0]
    heatmap_cols = [c for c in ["income", "spend", "freq",
                                 "recency", "clv"] if c in profile.columns]
    hmap_data = profile[heatmap_cols].copy()
    # Normalize each column to 0-1 for fair comparison
    hmap_norm = (hmap_data - hmap_data.min()) / (hmap_data.max() - hmap_data.min() + 1e-9)
    sns.heatmap(hmap_norm, annot=hmap_data.round(0), fmt="g",
                cmap="YlOrRd", ax=ax, linewidths=0.5,
                annot_kws={"size": 8})
    ax.set_title("Segment Profile Heatmap\n(colour=normalized, value=actual mean)")
    ax.tick_params(axis="x", rotation=20)

    # Box plot: monthly spend
    ax = axes[2, 1]
    seg_order = df_profiled["Segment"].value_counts().index.tolist()
    data_by_seg = [df_profiled.loc[df_profiled["Segment"] == s, "spend"].values
                   for s in seg_order]
    bp = ax.boxplot(data_by_seg, labels=seg_order, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], CLUSTER_PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Monthly Spend Distribution by Segment")
    ax.set_ylabel("Monthly Spend ($)")
    ax.tick_params(axis="x", rotation=20)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    # Box plot: CLV
    ax = axes[2, 2]
    data_clv = [df_profiled.loc[df_profiled["Segment"] == s, "clv"].values
                for s in seg_order]
    bp2 = ax.boxplot(data_clv, labels=seg_order, patch_artist=True,
                     medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp2["boxes"], CLUSTER_PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Customer Lifetime Value by Segment")
    ax.set_ylabel("CLV ($)")
    ax.tick_params(axis="x", rotation=20)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot_cluster_dashboard]  Saved  -->  {save_path}")


def plot_radar_chart(profile: pd.DataFrame,
                     save_path: str = "radar_chart.png") -> None:
    """
    Spider / radar chart comparing each segment across key metrics.
    Each axis is normalized to [0, 1].
    """
    radar_cols = [c for c in ["income", "spend", "freq", "clv"]
                  if c in profile.columns]

    # For recency: lower is better, so invert it
    has_recency = "recency" in profile.columns
    df_r = profile[radar_cols].copy()
    if has_recency:
        recency_norm = 1 - (profile["recency"] - profile["recency"].min()) / \
                       (profile["recency"].max() - profile["recency"].min() + 1e-9)
        df_r["recency_inv"] = recency_norm
        radar_cols_plot = radar_cols + ["recency_inv"]
        axis_labels     = [c.title() for c in radar_cols] + ["Recency\n(Inverted)"]
    else:
        radar_cols_plot = radar_cols
        axis_labels     = [c.title() for c in radar_cols]

    data_norm = df_r[radar_cols_plot if has_recency else radar_cols].copy()
    for col in data_norm.columns:
        col_min, col_max = data_norm[col].min(), data_norm[col].max()
        data_norm[col] = (data_norm[col] - col_min) / (col_max - col_min + 1e-9)

    N      = len(axis_labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10),
                           subplot_kw=dict(polar=True))
    fig.suptitle("Segment Radar Chart  (Normalized Metrics)",
                 fontsize=14, fontweight="bold")

    for i, (seg, row) in enumerate(data_norm.iterrows()):
        values = row.tolist() + [row.tolist()[0]]
        color  = CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
        ax.plot(angles, values, "o-", linewidth=2,
                color=color, label=str(seg))
        ax.fill(angles, values, alpha=0.12, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot_radar_chart]  Saved  -->  {save_path}")


# ──────────────────────────────────────────────────────────────
# SECTION 5  BUSINESS INTERPRETATION
# ──────────────────────────────────────────────────────────────

def print_business_interpretation(profile: pd.DataFrame) -> None:
    """Print a human-readable business summary of each segment."""
    print("\n" + "=" * 70)
    print("  BUSINESS INTERPRETATION OF CUSTOMER SEGMENTS")
    print("=" * 70)

    descriptions = {
        "Champions"       : "High spend, frequent buyers, recent purchasers, very high CLV.\n"
                            "  ACTION: Reward them. Offer VIP loyalty programs and early access.",
        "Loyal Customers" : "Regular buyers with above-average spend and solid CLV.\n"
                            "  ACTION: Upsell premium products. Send personalized offers.",
        "At-Risk"         : "Previously active but declining recency. Mid-range CLV.\n"
                            "  ACTION: Send win-back campaigns. Offer discounts to re-engage.",
        "New Customers"   : "Low recency (recent first purchase) but low frequency and CLV.\n"
                            "  ACTION: Onboarding emails. Provide incentives for second purchase.",
        "Hibernating"     : "Very high recency (long inactive), low spend, low CLV.\n"
                            "  ACTION: Last-chance reactivation offer or accept churn.",
    }

    for seg_name, row in profile.iterrows():
        size = int(row.get("Size", 0))
        pct  = row.get("Size_%", 0.0)
        print(f"\n  Segment : {seg_name}  ({size} customers, {pct:.1f}%)")
        print(f"  Avg Income    : ${row.get('income', 0):>8,.0f}")
        print(f"  Avg Spend/mo  : ${row.get('spend', 0):>8,.2f}")
        print(f"  Avg Frequency : {row.get('freq', 0):>8.1f}  purchases")
        print(f"  Avg Recency   : {row.get('recency', 0):>8.1f}  days ago")
        print(f"  Avg CLV       : ${row.get('clv', 0):>8,.2f}")
        desc = descriptions.get(seg_name,
                                 "  ACTION: Analyze further for targeted strategy.")
        print(f"  {desc}")

    print("\n" + "=" * 70)


# ──────────────────────────────────────────────────────────────
# SECTION 6  SUMMARY TABLE
# ──────────────────────────────────────────────────────────────

def print_summary(clustering_results: dict, k_metrics: dict) -> None:
    """Print model comparison metrics."""
    print("\n" + "=" * 72)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 72)
    print(f"  {'Model':<20} {'Clusters':>8} {'Silhouette':>12} "
          f"{'Davies-Bouldin':>16} {'Calinski-H':>12}")
    print("  " + "-" * 70)

    for name, res in clustering_results.items():
        sil = f"{res['silhouette']:.4f}" if res["silhouette"] else "  N/A"
        dbi = f"{res['dbi']:.4f}"        if res["dbi"]        else "  N/A"
        chi = f"{res['chi']:.2f}"        if res["chi"]        else "  N/A"
        print(f"  {name:<20} {res['n_clusters']:>8}   {sil:>11}   "
              f"{dbi:>15}   {chi:>11}")

    best_k = k_metrics["best_k"]
    best_s = k_metrics["silhouettes"][best_k]
    print("=" * 72)
    print(f"\n  Optimal K (Silhouette) : {best_k}  (score={best_s:.4f})")
    print("  Primary model          : KMeans  (most interpretable)")
    print("=" * 72)


# ──────────────────────────────────────────────────────────────
# STANDALONE RUN
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  cluster_model.py  -  Customer Segmentation Pipeline")
    print("=" * 60)

    # Step 1: Load & preprocess
    data = load_and_preprocess(
        filepath="customer_data.csv",
        eda=True,
        eda_save_path="eda_plots.png"
    )

    # Step 2: Find optimal K
    k_metrics = find_optimal_k(data["X_scaled"], k_range=range(2, 11))

    # Step 3: Elbow / Silhouette plot
    plot_elbow_silhouette(k_metrics, save_path="elbow_silhouette.png")

    # Step 4: Run all three clustering models
    clustering_results = run_clustering(data["X_scaled"],
                                        best_k=k_metrics["best_k"])

    # Step 5: Profile the KMeans segments
    df_profiled, profile = profile_segments(
        df_raw      = data["df_raw"],
        labels      = clustering_results["KMeans"]["labels"],
        feature_cols= data["feature_cols"]
    )

    # Step 6: Full visualization dashboard
    plot_cluster_dashboard(
        df_profiled        = df_profiled,
        profile            = profile,
        X_pca              = data["X_pca"],
        clustering_results = clustering_results,
        save_path          = "cluster_dashboard.png"
    )

    # Step 7: Radar chart
    plot_radar_chart(profile, save_path="radar_chart.png")

    # Step 8: Business interpretation
    print_business_interpretation(profile)

    # Step 9: Model summary
    print_summary(clustering_results, k_metrics)

    print("\n  All done! Files generated:")
    print("    customer_data.csv      - customer dataset (1000 records)")
    print("    eda_plots.png          - exploratory data analysis")
    print("    elbow_silhouette.png   - optimal K selection charts")
    print("    cluster_dashboard.png  - full segmentation dashboard")
    print("    radar_chart.png        - segment radar / spider chart")
