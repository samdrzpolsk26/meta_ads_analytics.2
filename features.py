"""
features.py
-----------
Feature engineering pipeline for Meta Ads campaign analysis.
Generates derived KPIs and temporal features from raw daily data.
"""

import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load and parse raw Meta Ads CSV export."""
    df = pd.read_csv(path, parse_dates=["date_start", "date_stop"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived metrics and temporal features.

    New columns created
    -------------------
    cost_per_reach      : spend / reach  — cost to reach one unique user
    reach_rate          : reach / impressions  — audience breadth vs frequency
    clicks_per_reach    : clicks / reach  — engagement from unique users
    efficiency_score    : composite score (high CTR, low CPC, low CPM = better)
    spend_intensity     : spend / max_daily_spend  — normalised budget utilisation
    day_of_week         : 0=Mon … 6=Sun
    week_number         : ISO week
    month               : month number
    is_weekend          : bool flag
    rolling_ctr_7d      : 7-day rolling mean CTR
    rolling_cpc_7d      : 7-day rolling mean CPC
    rolling_impressions_7d : 7-day rolling mean impressions
    impression_volatility : rolling std of impressions (7d)
    """
    df = df.copy()

    # ── Guard against zero denominators ──────────────────────────────────────
    df["reach"] = df["reach"].replace(0, np.nan)
    df["impressions"] = df["impressions"].replace(0, np.nan)
    df["cpc"] = df["cpc"].replace(0, np.nan)

    # ── Mark zero-spend / inactive days ──────────────────────────────────────
    df["is_active"] = (df["spend"] > 0).astype(int)

    # ── Core derived KPIs ─────────────────────────────────────────────────────
    df["cost_per_reach"] = df["spend"] / df["reach"]
    df["reach_rate"] = df["reach"] / df["impressions"]
    df["clicks_per_reach"] = df["clicks"] / df["reach"]

    # Efficiency score: Z-normalise then combine (higher = better day)
    # Only calculated over ACTIVE days; inactive days get worst possible score
    # CTR ↑ good, CPC ↓ good, CPM ↓ good
    active_mask = df["spend"] > 0
    # Use active-day stats for normalisation to avoid zero-day distortion
    ctr_mean, ctr_std = df.loc[active_mask, "ctr_%"].mean(), df.loc[active_mask, "ctr_%"].std()
    cpc_mean, cpc_std = df.loc[active_mask, "cpc"].mean(), df.loc[active_mask, "cpc"].std()
    cpm_mean, cpm_std = df.loc[active_mask, "cpm"].mean(), df.loc[active_mask, "cpm"].std()

    ctr_std = ctr_std if ctr_std > 0 else 1
    cpc_std = cpc_std if cpc_std > 0 else 1
    cpm_std = cpm_std if cpm_std > 0 else 1

    ctr_z = (df["ctr_%"] - ctr_mean) / ctr_std
    cpc_z = (df["cpc"] - cpc_mean) / cpc_std
    cpm_z = (df["cpm"] - cpm_mean) / cpm_std
    df["efficiency_score"] = (ctr_z - cpc_z - cpm_z) / 3

    # Inactive days receive a penalty (below the minimum active score)
    inactive_penalty = df.loc[active_mask, "efficiency_score"].min() - 2.0
    df.loc[~active_mask, "efficiency_score"] = inactive_penalty

    # Spend utilisation (relative to the maximum day)
    max_spend = df["spend"].max()
    df["spend_intensity"] = df["spend"] / max_spend if max_spend > 0 else 0

    # ── Temporal features ─────────────────────────────────────────────────────
    df["day_of_week"] = df["date_start"].dt.dayofweek          # 0=Mon
    df["week_number"] = df["date_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["date_start"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["day_name"] = df["date_start"].dt.day_name()

    # ── Rolling statistics (sorted by date) ───────────────────────────────────
    df = df.sort_values("date_start").reset_index(drop=True)
    df["rolling_ctr_7d"] = df["ctr_%"].rolling(7, min_periods=1).mean()
    df["rolling_cpc_7d"] = df["cpc"].rolling(7, min_periods=1).mean()
    df["rolling_impressions_7d"] = df["impressions"].rolling(7, min_periods=1).mean()
    df["impression_volatility"] = df["impressions"].rolling(7, min_periods=2).std().fillna(0)

    # Restore original zero values for display purposes
    df["reach"] = df["reach"].fillna(0)
    df["impressions"] = df["impressions"].fillna(0)
    df["cpc"] = df["cpc"].fillna(0)

    return df


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only numeric features used for ML models."""
    feature_cols = [
        "impressions", "clicks", "spend", "reach",
        "ctr_%", "cpc", "cpm",
        "cost_per_reach", "reach_rate", "clicks_per_reach",
        "efficiency_score", "spend_intensity", "is_active",
        "day_of_week", "is_weekend", "month",
        "rolling_ctr_7d", "rolling_cpc_7d", "rolling_impressions_7d",
        "impression_volatility",
    ]
    return df[feature_cols].fillna(0)
