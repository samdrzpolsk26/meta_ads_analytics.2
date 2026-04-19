"""
clustering.py
-------------
Unsupervised campaign performance classification using multiple ML algorithms.
Assigns each daily record to a performance tier (Excellent / Good / Average / Poor).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")


# ── Tier labels (ordered worst→best) ──────────────────────────────────────────
TIER_LABELS = {0: "🔴 Poor", 1: "🟡 Average", 2: "🟢 Good", 3: "💎 Excellent"}
TIER_COLORS = {0: "#E74C3C", 1: "#F39C12", 2: "#27AE60", 3: "#2980B9"}


def cluster_kmeans(X_scaled: np.ndarray, n_clusters: int = 4) -> np.ndarray:
    """KMeans clustering with multiple random initialisations."""
    km = KMeans(n_clusters=n_clusters, n_init=30, random_state=42)
    return km.fit_predict(X_scaled)


def cluster_gmm(X_scaled: np.ndarray, n_components: int = 4) -> np.ndarray:
    """Gaussian Mixture Model — soft probabilistic assignment."""
    gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                          n_init=10, random_state=42)
    return gmm.fit_predict(X_scaled)


def detect_anomalies(X_scaled: np.ndarray, contamination: float = 0.10) -> np.ndarray:
    """Isolation Forest anomaly detection. Returns 1=normal, -1=anomaly."""
    iso = IsolationForest(contamination=contamination, n_estimators=200,
                          random_state=42)
    return iso.fit_predict(X_scaled)


def rank_clusters_by_efficiency(df: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """
    Remap arbitrary cluster IDs to ordered performance tiers
    based on mean efficiency_score per cluster.
    0=Poor, 1=Average, 2=Good, 3=Excellent
    """
    tmp = df.copy()
    tmp["_label"] = labels
    mean_eff = tmp.groupby("_label")["efficiency_score"].mean().sort_values()
    remap = {old: new for new, old in enumerate(mean_eff.index)}
    return np.array([remap[l] for l in labels])


def evaluate_clustering(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """Compute silhouette and Davies-Bouldin scores."""
    unique = np.unique(labels)
    if len(unique) < 2:
        return {"silhouette": None, "davies_bouldin": None}
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    return {"silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4)}


def train_supervised_classifier(df: pd.DataFrame, feature_cols: list,
                                 target_col: str = "tier_kmeans") -> dict:
    """
    Train a Gradient Boosting classifier to predict performance tiers.
    Returns model, cross-val accuracy, and feature importances.
    """
    X = df[feature_cols].fillna(0)
    y = df[target_col]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        ))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    pipeline.fit(X, y)
    importances = pipeline.named_steps["clf"].feature_importances_
    feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    return {
        "model": pipeline,
        "cv_accuracy_mean": round(scores.mean(), 4),
        "cv_accuracy_std": round(scores.std(), 4),
        "feature_importances": feat_imp,
    }


def run_full_classification(df: pd.DataFrame, feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Orchestrate all clustering algorithms and append tier columns to df.

    Columns added
    -------------
    tier_kmeans   : KMeans-based tier (0–3)
    tier_gmm      : GMM-based tier (0–3)
    is_anomaly    : 1=normal, -1=anomaly (Isolation Forest)
    tier_label    : Human-readable tier from KMeans
    tier_color    : Hex colour for plotting
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix)

    # KMeans
    raw_km = cluster_kmeans(X_scaled)
    df["tier_kmeans"] = rank_clusters_by_efficiency(df, raw_km)

    # GMM
    raw_gmm = cluster_gmm(X_scaled)
    df["tier_gmm"] = rank_clusters_by_efficiency(df, raw_gmm)

    # Anomaly detection
    df["is_anomaly"] = detect_anomalies(X_scaled)

    # Human-readable labels
    df["tier_label"] = df["tier_kmeans"].map(TIER_LABELS)
    df["tier_color"] = df["tier_kmeans"].map(TIER_COLORS)

    return df, scaler, X_scaled
