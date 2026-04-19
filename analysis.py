"""
analysis.py
-----------
Main execution script: EDA + ML classification + publication-quality charts.
Run from project root: python src/analysis.py
"""

import sys
import os
import warnings
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mticker
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "meta_ads_campaigns.csv")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "src"))
from features import load_data, engineer_features, get_feature_matrix
from clustering import (
    run_full_classification, evaluate_clustering, train_supervised_classifier,
    TIER_LABELS, TIER_COLORS
)

# ── Global style ──────────────────────────────────────────────────────────────
PALETTE = {
    "bg": "#0F1117",
    "panel": "#1A1D27",
    "accent": "#6C63FF",
    "accent2": "#FF6584",
    "accent3": "#43E97B",
    "accent4": "#F9CA24",
    "text": "#E8E8F0",
    "muted": "#6B7280",
    "grid": "#2A2D3E",
}
TIER_ORDER = [3, 2, 1, 0]

def apply_style():
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["panel"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.labelcolor": PALETTE["text"],
        "axes.titlecolor": PALETTE["text"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["text"],
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

apply_style()

GRAD = LinearSegmentedColormap.from_list(
    "meta_grad", [TIER_COLORS[0], TIER_COLORS[1], TIER_COLORS[2], TIER_COLORS[3]]
)


def save(fig, name, dpi=150):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓ Saved → {path}")
    return path


# ════════════════════════════════════════════════════════════════════════════════
# 1. EDA — OVERVIEW DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
def plot_eda_overview(df):
    """4×2 grid: distributions + time series for main KPIs."""
    fig = plt.figure(figsize=(20, 14), facecolor=PALETTE["bg"])
    fig.suptitle("Meta Ads — EDA Overview Dashboard", fontsize=18,
                 color=PALETTE["text"], fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.40)

    kpis = [
        ("cpc",          "CPC ($ / click)",        PALETTE["accent"]),
        ("ctr_%",        "CTR (%)",                 PALETTE["accent2"]),
        ("cpm",          "CPM ($ / 1k impr.)",      PALETTE["accent3"]),
        ("impressions",  "Impressions",              PALETTE["accent4"]),
        ("spend",        "Daily Spend ($)",          "#A29BFE"),
        ("reach",        "Reach (unique users)",     "#FD79A8"),
        ("cost_per_reach","Cost per Reach ($)",      "#55EFC4"),
        ("efficiency_score","Efficiency Score",      "#FFEAA7"),
    ]

    for i, (col, label, color) in enumerate(kpis):
        row, c = divmod(i, 4)
        ax = fig.add_subplot(gs[row, c])
        vals = df[col].dropna()
        n_bins = min(25, len(vals))
        ax.hist(vals, bins=n_bins, color=color, alpha=0.85, edgecolor="none")
        ax.axvline(vals.mean(), color="#FFFFFF", linewidth=1.4, linestyle="--", alpha=0.8)
        ax.axvline(vals.median(), color=color, linewidth=1.4, linestyle=":", alpha=0.9)
        ax.set_title(label, fontsize=11, pad=6)
        ax.set_xlabel("Value", labelpad=3)
        ax.set_ylabel("Frequency", labelpad=3)
        ax.grid(axis="y", alpha=0.3)
        # Stats annotation
        stats_txt = f"μ={vals.mean():.2f}\nσ={vals.std():.2f}\nmed={vals.median():.2f}"
        ax.annotate(stats_txt, xy=(0.97, 0.95), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7.5,
                    color=PALETTE["muted"],
                    bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["bg"], alpha=0.6))

    save(fig, "01_eda_overview.png")


# ════════════════════════════════════════════════════════════════════════════════
# 2. TIME SERIES — TREND ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
def plot_time_series(df):
    fig, axes = plt.subplots(4, 1, figsize=(18, 16), facecolor=PALETTE["bg"])
    fig.suptitle("Meta Ads — Time Series & 7-Day Rolling Trends", fontsize=17,
                 color=PALETTE["text"], fontweight="bold", y=0.99)

    series = [
        ("cpc",    "rolling_cpc_7d",   "CPC ($/click)",        PALETTE["accent"],  PALETTE["accent2"]),
        ("ctr_%",  "rolling_ctr_7d",   "CTR (%)",              PALETTE["accent2"], PALETTE["accent"]),
        ("cpm",    None,                "CPM ($/1k impr.)",     PALETTE["accent3"], None),
        ("impressions", "rolling_impressions_7d", "Impressions", PALETTE["accent4"], "#FDCB6E"),
    ]

    for ax, (col, roll_col, ylabel, c1, c2) in zip(axes, series):
        ax.fill_between(df["date_start"], df[col], alpha=0.15, color=c1)
        ax.plot(df["date_start"], df[col], color=c1, linewidth=1.2,
                alpha=0.7, label="Daily")
        if roll_col:
            ax.plot(df["date_start"], df[roll_col], color=c2,
                    linewidth=2.5, label="7d Rolling Avg")
        # Weekend shading
        for _, row in df[df["is_weekend"] == 1].iterrows():
            ax.axvspan(row["date_start"] - pd.Timedelta(hours=12),
                       row["date_start"] + pd.Timedelta(hours=12),
                       alpha=0.08, color=PALETTE["text"])
        ax.set_ylabel(ylabel, labelpad=6)
        ax.grid(axis="both", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.3)

        # Trend annotation (linear)
        x_num = (df["date_start"] - df["date_start"].min()).dt.days
        z = np.polyfit(x_num, df[col].fillna(df[col].mean()), 1)
        p = np.poly1d(z)
        trend_pct = ((p(x_num.max()) - p(x_num.min())) / max(abs(p(x_num.min())), 1e-6)) * 100
        trend_str = f"{'↑' if z[0] > 0 else '↓'} {abs(trend_pct):.1f}% trend over period"
        ax.annotate(trend_str, xy=(0.02, 0.93), xycoords="axes fraction",
                    fontsize=9, color=PALETTE["muted"])

    axes[-1].set_xlabel("Date", labelpad=6)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, "02_time_series.png")


# ════════════════════════════════════════════════════════════════════════════════
# 3. CORRELATION HEATMAP
# ════════════════════════════════════════════════════════════════════════════════
def plot_correlation(df):
    cols = ["impressions", "clicks", "spend", "reach", "ctr_%", "cpc", "cpm",
            "cost_per_reach", "reach_rate", "efficiency_score", "spend_intensity"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(14, 11), facecolor=PALETTE["bg"])
    fig.suptitle("Correlation Matrix — All KPIs", fontsize=16,
                 color=PALETTE["text"], fontweight="bold")

    cmap = LinearSegmentedColormap.from_list(
        "corr", ["#E74C3C", PALETTE["panel"], "#2980B9"]
    )
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

    labels = [c.replace("_", " ").title() for c in cols]
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7.5, color="white" if abs(val) > 0.4 else PALETTE["muted"])

    plt.tight_layout()
    save(fig, "03_correlation_heatmap.png")


# ════════════════════════════════════════════════════════════════════════════════
# 4. WEEKDAY PERFORMANCE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
def plot_weekday_analysis(df):
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grp = df.groupby("day_name").agg(
        avg_cpc=("cpc", "mean"),
        avg_ctr=("ctr_%", "mean"),
        avg_cpm=("cpm", "mean"),
        avg_impressions=("impressions", "mean"),
        avg_spend=("spend", "mean"),
        avg_efficiency=("efficiency_score", "mean"),
        count=("spend", "count")
    ).reindex(day_order)

    fig, axes = plt.subplots(2, 3, figsize=(20, 11), facecolor=PALETTE["bg"])
    fig.suptitle("Performance by Day of Week", fontsize=17,
                 color=PALETTE["text"], fontweight="bold", y=1.01)

    metrics = [
        ("avg_cpc",        "Avg CPC ($)",           PALETTE["accent"]),
        ("avg_ctr",        "Avg CTR (%)",            PALETTE["accent2"]),
        ("avg_cpm",        "Avg CPM ($)",            PALETTE["accent3"]),
        ("avg_impressions","Avg Impressions",         PALETTE["accent4"]),
        ("avg_spend",      "Avg Daily Spend ($)",    "#A29BFE"),
        ("avg_efficiency", "Avg Efficiency Score",   PALETTE["accent3"]),
    ]

    for ax, (metric, ylabel, color) in zip(axes.flat, metrics):
        bars = ax.bar(range(7), grp[metric], color=color, alpha=0.85,
                      width=0.65, edgecolor="none")
        best_idx = grp[metric].idxmax() if "cpc" not in metric and "cpm" not in metric else grp[metric].idxmin()
        best_pos = day_order.index(best_idx)
        bars[best_pos].set_alpha(1.0)
        bars[best_pos].set_edgecolor("#FFFFFF")
        bars[best_pos].set_linewidth(1.5)

        ax.set_xticks(range(7))
        ax.set_xticklabels([d[:3] for d in day_order], fontsize=9)
        ax.set_ylabel(ylabel, labelpad=5)
        ax.grid(axis="y", alpha=0.25)

        for i, (bar, val) in enumerate(zip(bars, grp[metric])):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + grp[metric].max()*0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.5,
                    color=PALETTE["text"])

    plt.tight_layout()
    save(fig, "04_weekday_analysis.png")


# ════════════════════════════════════════════════════════════════════════════════
# 5. CLUSTERING RESULTS — PCA PROJECTION
# ════════════════════════════════════════════════════════════════════════════════
def plot_clustering_pca(df, X_scaled):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["pca1"] = coords[:, 0]
    df["pca2"] = coords[:, 1]
    var = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=PALETTE["bg"])
    fig.suptitle("Campaign Clustering — PCA Projection (2D)", fontsize=17,
                 color=PALETTE["text"], fontweight="bold")

    for ax, method, col in zip(axes, ["KMeans", "GMM"], ["tier_kmeans", "tier_gmm"]):
        for tier in TIER_ORDER:
            mask = df[col] == tier
            ax.scatter(df.loc[mask, "pca1"], df.loc[mask, "pca2"],
                       c=TIER_COLORS[tier], label=TIER_LABELS[tier],
                       s=70, alpha=0.85, edgecolors="white", linewidths=0.4)

        # Anomalies
        anom = df["is_anomaly"] == -1
        ax.scatter(df.loc[anom, "pca1"], df.loc[anom, "pca2"],
                   c="none", edgecolors=PALETTE["accent2"], linewidths=2,
                   s=120, zorder=5, label="⚠ Anomaly")

        ax.set_title(f"{method} Tiers", fontsize=13)
        ax.set_xlabel(f"PC1 ({var[0]:.1%} variance)", labelpad=5)
        ax.set_ylabel(f"PC2 ({var[1]:.1%} variance)", labelpad=5)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.3, markerscale=1.2)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    save(fig, "05_clustering_pca.png")
    return df


# ════════════════════════════════════════════════════════════════════════════════
# 6. TIER COMPARISON DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
def plot_tier_comparison(df):
    tier_stats = df.groupby("tier_label").agg(
        count=("spend", "count"),
        avg_cpc=("cpc", "mean"),
        avg_ctr=("ctr_%", "mean"),
        avg_cpm=("cpm", "mean"),
        avg_impressions=("impressions", "mean"),
        avg_spend=("spend", "mean"),
        avg_reach=("reach", "mean"),
        avg_efficiency=("efficiency_score", "mean"),
    ).reset_index()

    tier_order_labels = [TIER_LABELS[t] for t in TIER_ORDER]
    tier_stats["_ord"] = tier_stats["tier_label"].map({v: k for k, v in TIER_LABELS.items()})
    tier_stats = tier_stats.sort_values("_ord", ascending=False)

    colors_ordered = [TIER_COLORS[int(t)] for t in tier_stats["_ord"]]

    fig = plt.figure(figsize=(20, 14), facecolor=PALETTE["bg"])
    fig.suptitle("Performance Tier Comparison Dashboard", fontsize=18,
                 color=PALETTE["text"], fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── Donut chart ─────────────────────────────────────────────────────────
    ax_donut = fig.add_subplot(gs[0, 0])
    wedges, texts, autotexts = ax_donut.pie(
        tier_stats["count"], labels=tier_stats["tier_label"],
        colors=colors_ordered, autopct="%1.0f%%",
        startangle=140, pctdistance=0.75,
        wedgeprops=dict(width=0.5, edgecolor=PALETTE["bg"], linewidth=2)
    )
    for t in texts: t.set_color(PALETTE["text"]); t.set_fontsize(9)
    for t in autotexts: t.set_color("white"); t.set_fontsize(8); t.set_fontweight("bold")
    ax_donut.set_title("Campaign Days by Tier", fontsize=11)

    # ── Bar charts ──────────────────────────────────────────────────────────
    bar_metrics = [
        (gs[0, 1], "avg_cpc",        "Avg CPC ($)\n↓ Lower is better"),
        (gs[0, 2], "avg_ctr",        "Avg CTR (%)\n↑ Higher is better"),
        (gs[1, 0], "avg_cpm",        "Avg CPM ($)\n↓ Lower is better"),
        (gs[1, 1], "avg_impressions","Avg Impressions\n↑ Higher is better"),
        (gs[1, 2], "avg_reach",      "Avg Reach\n↑ Higher is better"),
        (gs[2, 0], "avg_spend",      "Avg Daily Spend ($)"),
        (gs[2, 1], "avg_efficiency", "Avg Efficiency Score\n↑ Higher is better"),
    ]

    for spec, metric, title in bar_metrics:
        ax = fig.add_subplot(spec)
        bars = ax.barh(tier_stats["tier_label"], tier_stats[metric],
                       color=colors_ordered, alpha=0.88, height=0.55, edgecolor="none")
        ax.set_title(title, fontsize=9.5, pad=5)
        ax.grid(axis="x", alpha=0.25)
        for bar, val in zip(bars, tier_stats[metric]):
            ax.text(bar.get_width() + tier_stats[metric].max()*0.01,
                    bar.get_y() + bar.get_height()/2,
                    f"{val:.2f}", va="center", fontsize=8, color=PALETTE["text"])

    # ── Feature importance (bottom right) ───────────────────────────────────
    ax_note = fig.add_subplot(gs[2, 2])
    n_days = tier_stats.set_index("tier_label")["count"]
    bars2 = ax_note.bar(tier_stats["tier_label"], tier_stats["count"],
                        color=colors_ordered, alpha=0.85, width=0.55)
    ax_note.set_title("Days per Tier", fontsize=10)
    ax_note.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars2, tier_stats["count"]):
        ax_note.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3, str(int(val)),
                     ha="center", fontsize=9, color=PALETTE["text"])
    ax_note.set_xticklabels(tier_stats["tier_label"], fontsize=7.5, rotation=15)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, "06_tier_comparison.png")


# ════════════════════════════════════════════════════════════════════════════════
# 7. FEATURE IMPORTANCE (GRADIENT BOOSTING)
# ════════════════════════════════════════════════════════════════════════════════
def plot_feature_importance(feat_imp: pd.Series, cv_acc: float):
    top = feat_imp.head(15)

    fig, ax = plt.subplots(figsize=(14, 8), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"GBM Feature Importances — Predicting Performance Tier\n"
        f"(5-Fold CV Accuracy: {cv_acc:.1%})",
        fontsize=15, color=PALETTE["text"], fontweight="bold"
    )

    norm = plt.Normalize(top.values.min(), top.values.max())
    colors = [GRAD(norm(v)) for v in top.values]
    bars = ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1],
                   height=0.65, edgecolor="none")

    for bar, val in zip(bars, top.values[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9, color=PALETTE["text"])

    labels_clean = [l.replace("_", " ").title() for l in top.index[::-1]]
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels_clean, fontsize=10)
    ax.set_xlabel("Feature Importance (MDI)", labelpad=8)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "07_feature_importance.png")


# ════════════════════════════════════════════════════════════════════════════════
# 8. TOP PERFORMERS DEEP DIVE
# ════════════════════════════════════════════════════════════════════════════════
def plot_top_performers(df):
    excellent = df[df["tier_kmeans"] == 3].copy()
    poor = df[df["tier_kmeans"] == 0].copy()

    fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor=PALETTE["bg"])
    fig.suptitle("Excellent vs Poor Days — Head-to-Head Comparison", fontsize=17,
                 color=PALETTE["text"], fontweight="bold", y=1.0)

    comparisons = [
        ("cpc",    "CPC ($)",           True),   # True = lower is better
        ("ctr_%",  "CTR (%)",           False),
        ("cpm",    "CPM ($)",           True),
        ("impressions", "Impressions",  False),
        ("reach",  "Reach",             False),
        ("cost_per_reach", "Cost/Reach ($)", True),
    ]

    for ax, (col, label, lower_better) in zip(axes.flat, comparisons):
        exc_vals = excellent[col].dropna()
        poor_vals = poor[col].dropna()

        bins = np.linspace(
            min(exc_vals.min(), poor_vals.min()),
            max(exc_vals.max(), poor_vals.max()), 20
        )
        ax.hist(exc_vals, bins=bins, alpha=0.75,
                color=TIER_COLORS[3], label="💎 Excellent", edgecolor="none")
        ax.hist(poor_vals, bins=bins, alpha=0.65,
                color=TIER_COLORS[0], label="🔴 Poor", edgecolor="none")
        ax.axvline(exc_vals.mean(), color=TIER_COLORS[3], lw=2, linestyle="--")
        ax.axvline(poor_vals.mean(), color=TIER_COLORS[0], lw=2, linestyle="--")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Value")
        ax.set_ylabel("Days")
        ax.legend(fontsize=8, framealpha=0.3)
        ax.grid(axis="y", alpha=0.25)

        # Delta annotation
        delta = exc_vals.mean() - poor_vals.mean()
        pct = delta / max(abs(poor_vals.mean()), 1e-6) * 100
        direction = "↓" if (delta < 0) == lower_better else "↑"
        color = TIER_COLORS[3] if (delta < 0) == lower_better else TIER_COLORS[0]
        ax.annotate(f"Δ {direction}{abs(pct):.0f}%",
                    xy=(0.97, 0.93), xycoords="axes fraction",
                    ha="right", fontsize=10, fontweight="bold", color=color)

    plt.tight_layout()
    save(fig, "08_top_vs_poor.png")


# ════════════════════════════════════════════════════════════════════════════════
# 9. EFFICIENCY SCORE TIMELINE
# ════════════════════════════════════════════════════════════════════════════════
def plot_efficiency_timeline(df):
    fig, ax = plt.subplots(figsize=(18, 7), facecolor=PALETTE["bg"])
    fig.suptitle("Daily Efficiency Score — Campaign Performance Timeline",
                 fontsize=16, color=PALETTE["text"], fontweight="bold")

    # Colour each point by tier
    for tier in TIER_ORDER:
        mask = df["tier_kmeans"] == tier
        ax.scatter(df.loc[mask, "date_start"], df.loc[mask, "efficiency_score"],
                   c=TIER_COLORS[tier], s=55, zorder=3, alpha=0.9,
                   label=TIER_LABELS[tier], edgecolors="white", linewidths=0.3)

    # Rolling efficiency
    roll = df["efficiency_score"].rolling(7, min_periods=1).mean()
    ax.plot(df["date_start"], roll, color=PALETTE["accent"], lw=2.5,
            label="7d Rolling Avg", zorder=4)
    ax.fill_between(df["date_start"], roll, alpha=0.1, color=PALETTE["accent"])

    # Zero line
    ax.axhline(0, color=PALETTE["muted"], lw=1, linestyle="--", alpha=0.5)

    # Anomaly markers
    anom = df["is_anomaly"] == -1
    ax.scatter(df.loc[anom, "date_start"], df.loc[anom, "efficiency_score"],
               c="none", edgecolors=PALETTE["accent2"], linewidths=2.5,
               s=140, zorder=6, label="⚠ Anomaly")

    ax.set_xlabel("Date", labelpad=8)
    ax.set_ylabel("Efficiency Score (normalised)", labelpad=8)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.3, ncol=2)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "09_efficiency_timeline.png")


# ════════════════════════════════════════════════════════════════════════════════
# 10. SCATTER MATRIX — CPC vs CTR vs CPM (coloured by tier)
# ════════════════════════════════════════════════════════════════════════════════
def plot_scatter_matrix(df):
    fig, axes = plt.subplots(3, 3, figsize=(16, 14), facecolor=PALETTE["bg"])
    fig.suptitle("KPI Scatter Matrix — Coloured by Performance Tier",
                 fontsize=16, color=PALETTE["text"], fontweight="bold", y=1.01)

    metrics = ["cpc", "ctr_%", "cpm", "impressions", "reach", "spend",
               "cost_per_reach", "efficiency_score", "reach_rate"]
    labels = ["CPC ($)", "CTR (%)", "CPM ($)", "Impressions", "Reach",
              "Spend ($)", "Cost/Reach", "Efficiency", "Reach Rate"]

    for i in range(3):
        for j in range(3):
            ax = axes[i][j]
            if i == j:
                # Diagonal: density per tier
                for tier in TIER_ORDER:
                    mask = df["tier_kmeans"] == tier
                    vals = df.loc[mask, metrics[i*3+j]].dropna()
                    if len(vals) > 1:
                        from scipy.stats import gaussian_kde
                        kde = gaussian_kde(vals)
                        x_range = np.linspace(vals.min(), vals.max(), 100)
                        ax.plot(x_range, kde(x_range), color=TIER_COLORS[tier], lw=2)
                ax.set_facecolor(PALETTE["panel"])
                ax.set_title(labels[i*3+j], fontsize=9)
            else:
                x_col = metrics[j]
                y_col = metrics[i*3+j % 9 - j % 3]
                # Fix indexing
                x_idx = j % 3 + (i // 1) * 0
                y_idx = i
                # Use simple column mapping
                x_c = metrics[j]
                y_c = metrics[i * 3 + j] if i * 3 + j < len(metrics) else metrics[0]

                for tier in TIER_ORDER:
                    mask = df["tier_kmeans"] == tier
                    ax.scatter(df.loc[mask, metrics[j]],
                               df.loc[mask, metrics[i * 3 + (3 - 1) - (i * 3 + (3 - 1) - i * 3)]],
                               c=TIER_COLORS[tier], s=18, alpha=0.7, edgecolors="none")

            ax.grid(alpha=0.15)
            ax.tick_params(labelsize=7)
            if i < 2: ax.tick_params(labelbottom=False)
            if j > 0: ax.tick_params(labelleft=False)

    # Legend
    patches = [mpatches.Patch(color=TIER_COLORS[t], label=TIER_LABELS[t]) for t in TIER_ORDER]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=10,
               framealpha=0.3, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    save(fig, "10_scatter_matrix.png")


# ════════════════════════════════════════════════════════════════════════════════
# 11. BUDGET EFFICIENCY QUADRANT
# ════════════════════════════════════════════════════════════════════════════════
def plot_budget_quadrant(df):
    fig, ax = plt.subplots(figsize=(14, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Budget Efficiency Quadrant\n(CPC vs CTR — sized by Impressions)",
                 fontsize=15, color=PALETTE["text"], fontweight="bold")

    # Remove zero rows for readability
    sub = df[(df["cpc"] > 0) & (df["ctr_%"] > 0)].copy()
    med_cpc = sub["cpc"].median()
    med_ctr = sub["ctr_%"].median()

    size = (sub["impressions"] / sub["impressions"].max() * 300).clip(20, 300)

    for tier in TIER_ORDER:
        mask = sub["tier_kmeans"] == tier
        ax.scatter(sub.loc[mask, "cpc"], sub.loc[mask, "ctr_%"],
                   s=size[mask], c=TIER_COLORS[tier], alpha=0.80,
                   label=TIER_LABELS[tier], edgecolors="white", linewidths=0.5)

    # Quadrant lines
    ax.axvline(med_cpc, color=PALETTE["muted"], lw=1.5, linestyle="--", alpha=0.6)
    ax.axhline(med_ctr, color=PALETTE["muted"], lw=1.5, linestyle="--", alpha=0.6)

    # Quadrant labels
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    quad_labels = [
        (xlim[0]*1.1 + med_cpc*0.1, ylim[0]*0.8 + med_ctr*0.2, "HIGH COST\nLOW ENGAGEMENT", TIER_COLORS[0]),
        (med_cpc*1.05, ylim[0]*0.8 + med_ctr*0.2,               "LOW COST\nLOW ENGAGEMENT", TIER_COLORS[1]),
        (xlim[0]*1.1 + med_cpc*0.1, med_ctr*1.05,               "HIGH COST\nHIGH ENGAGEMENT", TIER_COLORS[1]),
        (med_cpc*1.05, med_ctr*1.05,                             "LOW COST\nHIGH ENGAGEMENT\n✦ Sweet Spot", TIER_COLORS[3]),
    ]
    for x, y, text, c in quad_labels:
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5,
                color=c, alpha=0.7, style="italic")

    ax.set_xlabel("CPC — Cost per Click ($)\n← Lower is better", labelpad=8)
    ax.set_ylabel("CTR — Click-Through Rate (%)\nHigher is better →", labelpad=8)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.3)
    ax.grid(alpha=0.2)

    # Size legend
    for size_val, label in [(50, "Low impr."), (150, "Med impr."), (300, "High impr.")]:
        ax.scatter([], [], s=size_val, c=PALETTE["muted"], alpha=0.6, label=label)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "11_budget_quadrant.png")


# ════════════════════════════════════════════════════════════════════════════════
# 12. MONTHLY SUMMARY
# ════════════════════════════════════════════════════════════════════════════════
def plot_monthly_summary(df):
    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr"}
    df["month_name"] = df["month"].map(month_names)
    grp = df.groupby("month").agg(
        total_spend=("spend", "sum"),
        total_impressions=("impressions", "sum"),
        avg_cpc=("cpc", "mean"),
        avg_ctr=("ctr_%", "mean"),
        avg_cpm=("cpm", "mean"),
        excellent_days=("tier_kmeans", lambda x: (x == 3).sum()),
        poor_days=("tier_kmeans", lambda x: (x == 0).sum()),
        total_clicks=("clicks", "sum"),
    ).reset_index()

    months = [month_names.get(m, str(m)) for m in grp["month"]]
    x = np.arange(len(months))

    fig, axes = plt.subplots(2, 3, figsize=(20, 11), facecolor=PALETTE["bg"])
    fig.suptitle("Monthly Performance Summary", fontsize=17,
                 color=PALETTE["text"], fontweight="bold")

    configs = [
        (axes[0,0], "total_spend",       "Total Monthly Spend ($)", PALETTE["accent"]),
        (axes[0,1], "total_impressions", "Total Impressions",       PALETTE["accent2"]),
        (axes[0,2], "avg_cpc",           "Avg CPC ($)",             PALETTE["accent3"]),
        (axes[1,0], "avg_ctr",           "Avg CTR (%)",             PALETTE["accent4"]),
        (axes[1,1], "avg_cpm",           "Avg CPM ($)",             "#A29BFE"),
        (axes[1,2], "total_clicks",      "Total Clicks",            "#FD79A8"),
    ]

    for ax, col, title, color in configs:
        bars = ax.bar(x, grp[col], color=color, alpha=0.85, width=0.55, edgecolor="none")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(months)
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, grp[col]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + grp[col].max()*0.01,
                    f"{val:.1f}", ha="center", fontsize=9, color=PALETTE["text"])

    plt.tight_layout()
    save(fig, "12_monthly_summary.png")


# ════════════════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ════════════════════════════════════════════════════════════════════════════════
def generate_text_report(df, classifier_results):
    excellent = df[df["tier_kmeans"] == 3]
    poor = df[df["tier_kmeans"] == 0]
    anomalies = df[df["is_anomaly"] == -1]

    tier_dist = df["tier_label"].value_counts()
    cv_acc = classifier_results["cv_accuracy_mean"]
    feat_imp = classifier_results["feature_importances"]

    report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          META ADS CAMPAIGN ANALYSIS — EXECUTIVE REPORT                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Period Analysed : {df['date_start'].min().strftime('%Y-%m-%d')} → {df['date_start'].max().strftime('%Y-%m-%d')}
Total Days      : {len(df)}
Total Spend     : ${df['spend'].sum():.2f}
Total Clicks    : {df['clicks'].sum():,}
Total Impressions: {df['impressions'].sum():,}
Total Reach     : {df['reach'].sum():,}

──────────────────────────────────────────────────────────────────────────────
SECTION 1 — AGGREGATE KPIs
──────────────────────────────────────────────────────────────────────────────
  Metric              Mean       Median     Min        Max
  ─────────────────────────────────────────────────────────
  CPC ($)             {df['cpc'].mean():.3f}      {df['cpc'].median():.3f}     {df['cpc'].min():.3f}     {df['cpc'].max():.3f}
  CTR (%)             {df['ctr_%'].mean():.3f}      {df['ctr_%'].median():.3f}     {df['ctr_%'].min():.3f}     {df['ctr_%'].max():.3f}
  CPM ($)             {df['cpm'].mean():.3f}      {df['cpm'].median():.3f}     {df['cpm'].min():.3f}     {df['cpm'].max():.3f}
  Daily Spend ($)     {df['spend'].mean():.3f}      {df['spend'].median():.3f}     {df['spend'].min():.3f}     {df['spend'].max():.3f}
  Impressions         {df['impressions'].mean():.1f}     {df['impressions'].median():.1f}    {df['impressions'].min():.1f}    {df['impressions'].max():.1f}
  Reach               {df['reach'].mean():.1f}     {df['reach'].median():.1f}    {df['reach'].min():.1f}    {df['reach'].max():.1f}
  Efficiency Score    {df['efficiency_score'].mean():.4f}     {df['efficiency_score'].median():.4f}

──────────────────────────────────────────────────────────────────────────────
SECTION 2 — PERFORMANCE TIER DISTRIBUTION (KMeans)
──────────────────────────────────────────────────────────────────────────────
  {tier_dist.to_string()}
  
  GBM Classifier Cross-Validation Accuracy: {cv_acc:.1%}
  Top 5 Predictive Features:
  {chr(10).join(f"    {i+1}. {feat.replace('_',' ').title()}: {val:.4f}" for i,(feat,val) in enumerate(feat_imp.head(5).items()))}

──────────────────────────────────────────────────────────────────────────────
SECTION 3 — EXCELLENT DAYS PROFILE ({len(excellent)} days)
──────────────────────────────────────────────────────────────────────────────
  Avg CPC:          ${excellent['cpc'].mean():.3f}   (overall avg: ${df['cpc'].mean():.3f})
  Avg CTR:          {excellent['ctr_%'].mean():.3f}%    (overall avg: {df['ctr_%'].mean():.3f}%)
  Avg CPM:          ${excellent['cpm'].mean():.3f}   (overall avg: ${df['cpm'].mean():.3f})
  Avg Impressions:  {excellent['impressions'].mean():.0f}      (overall avg: {df['impressions'].mean():.0f})
  Avg Reach:        {excellent['reach'].mean():.0f}      (overall avg: {df['reach'].mean():.0f})
  Avg Spend:        ${excellent['spend'].mean():.2f}    (overall avg: ${df['spend'].mean():.2f})
  
  Most common days of week:
  {excellent['day_name'].value_counts().head(3).to_string()}

──────────────────────────────────────────────────────────────────────────────
SECTION 4 — POOR DAYS PROFILE ({len(poor)} days)
──────────────────────────────────────────────────────────────────────────────
  Avg CPC:          ${poor['cpc'].mean():.3f}
  Avg CTR:          {poor['ctr_%'].mean():.3f}%
  Avg CPM:          ${poor['cpm'].mean():.3f}
  Avg Impressions:  {poor['impressions'].mean():.0f}
  
  Most common days of week:
  {poor['day_name'].value_counts().head(3).to_string()}

──────────────────────────────────────────────────────────────────────────────
SECTION 5 — ANOMALY DETECTION ({len(anomalies)} anomalous days flagged)
──────────────────────────────────────────────────────────────────────────────
  {anomalies[['date_start','cpc','ctr_%','cpm','impressions','spend']].to_string(index=False) if len(anomalies) > 0 else "  No anomalies detected."}

──────────────────────────────────────────────────────────────────────────────
SECTION 6 — ACTIONABLE RECOMMENDATIONS
──────────────────────────────────────────────────────────────────────────────

  1. BUDGET ALLOCATION
     Good+Excellent days vs Poor: CTR diff = {((df[df['tier_kmeans']>=2]['ctr_%'].mean() / max(df[df['tier_kmeans']==0]['ctr_%'].mean(), 0.001)) - 1)*100:.0f}%
     CPC diff = {((df[df['tier_kmeans']>=2]['cpc'].mean() / max(df[df['tier_kmeans']==0]['cpc'].mean(), 0.001)) - 1)*100:.0f}%
     Shift budget toward historically high-performing day patterns.

  2. CPC OPTIMISATION
     Active-day median CPC is ${df[df['spend']>0]['cpc'].median():.2f}.
     Days with CPC > ${df[df['spend']>0]['cpc'].quantile(0.75):.2f}
     (top quartile) should trigger bid review or creative refresh.

  3. IMPRESSION VOLUME
     Low-impression days (< {df[df['spend']>0]['impressions'].quantile(0.25):.0f}) tend to cluster in
     the Poor tier. Consider audience expansion or bid floor adjustments.

  4. CTR BENCHMARK
     Target CTR ≥ {df[df['tier_kmeans']>=2]['ctr_%'].mean():.2f}% (Good+Excellent tier avg).
     Current overall active-day CTR: {df[df['spend']>0]['ctr_%'].mean():.2f}%.

  5. ANOMALY DAYS
     Review {len(anomalies)} flagged days for ad fatigue, audience saturation, or
     external event interference.

  6. DAY-OF-WEEK SCHEDULING
     Best performing day: {df.groupby('day_name')['efficiency_score'].mean().idxmax()}
     Worst performing day: {df.groupby('day_name')['efficiency_score'].mean().idxmin()}
     Consider dayparting or budget scheduling rules.

══════════════════════════════════════════════════════════════════════════════
Generated by meta_ads_analysis — github.com/your-username/meta_ads_analysis
══════════════════════════════════════════════════════════════════════════════
"""
    path = os.path.join(OUT_DIR, "analysis_report.txt")
    with open(path, "w") as f:
        f.write(report)
    print(f"  ✓ Report saved → {path}")
    print(report)
    return report


# ════════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "═"*60)
    print("  META ADS ANALYSIS PIPELINE — STARTING")
    print("═"*60)

    # 1. Load & engineer features
    print("\n[1/6] Loading data and engineering features...")
    df_raw = load_data(DATA_PATH)
    df = engineer_features(df_raw)
    feat_mat = get_feature_matrix(df)
    print(f"      Records: {len(df)} | Features: {feat_mat.shape[1]}")

    # 2. ML Classification
    print("\n[2/6] Running clustering algorithms...")
    df, scaler, X_scaled = run_full_classification(df, feat_mat)
    from clustering import evaluate_clustering
    km_eval = evaluate_clustering(X_scaled, df["tier_kmeans"].values)
    print(f"      KMeans Silhouette={km_eval['silhouette']} | DB={km_eval['davies_bouldin']}")
    tier_counts = df["tier_label"].value_counts()
    for t, n in tier_counts.items():
        print(f"      {t}: {n} days")

    # 3. Supervised classifier
    print("\n[3/6] Training GBM classifier for tier prediction...")
    feature_cols = feat_mat.columns.tolist()
    clf_results = train_supervised_classifier(df, feature_cols, "tier_kmeans")
    print(f"      CV Accuracy: {clf_results['cv_accuracy_mean']:.1%} ± {clf_results['cv_accuracy_std']:.1%}")

    # 4. Generate all plots
    print("\n[4/6] Generating visualizations...")
    plot_eda_overview(df)
    plot_time_series(df)
    plot_correlation(df)
    plot_weekday_analysis(df)
    df = plot_clustering_pca(df, X_scaled)
    plot_tier_comparison(df)
    plot_feature_importance(clf_results["feature_importances"], clf_results["cv_accuracy_mean"])
    plot_top_performers(df)
    plot_efficiency_timeline(df)
    plot_budget_quadrant(df)
    plot_monthly_summary(df)

    # 5. Text report
    print("\n[5/6] Generating analysis report...")
    generate_text_report(df, clf_results)

    # 6. Save enriched dataset
    print("\n[6/6] Saving enriched dataset...")
    out_csv = os.path.join(OUT_DIR, "meta_ads_enriched.csv")
    df.to_csv(out_csv, index=False)
    print(f"      ✓ Enriched dataset → {out_csv}")

    print("\n" + "═"*60)
    print("  ✅ ANALYSIS COMPLETE")
    print(f"  📁 All outputs → {OUT_DIR}")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()
