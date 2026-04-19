# 📊 Meta Ads Campaign Analysis

> End-to-end EDA + ML-based performance classification for Meta Ads daily campaign data.  
> Focuses on **CPC optimisation**, **impression volume**, **CTR efficiency**, and **budget intelligence** — without relying on conversion tracking.

---

## 🗂️ Project Structure

```
meta_ads_analysis/
├── data/
│   └── meta_ads_campaigns.csv       # Raw Meta Ads export (daily granularity)
├── src/
│   ├── features.py                  # Feature engineering pipeline
│   ├── clustering.py                # ML classification models
│   └── analysis.py                  # Main EDA + visualisation logic
├── outputs/                         # Auto-generated charts, report, enriched CSV
│   ├── 01_eda_overview.png
│   ├── 02_time_series.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_weekday_analysis.png
│   ├── 05_clustering_pca.png
│   ├── 06_tier_comparison.png
│   ├── 07_feature_importance.png
│   ├── 08_top_vs_poor.png
│   ├── 09_efficiency_timeline.png
│   ├── 11_budget_quadrant.png
│   ├── 12_monthly_summary.png
│   ├── analysis_report.txt          # Executive text report
│   └── meta_ads_enriched.csv        # Original data + all engineered features + tiers
├── main.py                          # Entry point
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/your-username/meta_ads_analysis.git
cd meta_ads_analysis
pip install -r requirements.txt
```

### 2. Place your data

Export your Meta Ads data as a CSV with the following columns and drop it in `data/`:

| Column | Type | Description |
|---|---|---|
| `impressions` | int | Total impressions |
| `clicks` | int | Total link clicks |
| `spend` | float | Amount spent (USD) |
| `reach` | int | Unique accounts reached |
| `date_start` | date | Day start (YYYY-MM-DD) |
| `date_stop` | date | Day stop (YYYY-MM-DD) |
| `conversions` | float | Conversion events |
| `conversion_value` | float | Conversion value |
| `ctr_%` | float | Click-through rate % |
| `cpc` | float | Cost per click |
| `cpm` | float | Cost per 1,000 impressions |

### 3. Run

```bash
python main.py
```

All charts and the executive report will be written to `outputs/`.

---

## 🔬 Analysis Pipeline

### Stage 1 — Feature Engineering (`src/features.py`)

The raw 11-column export is enriched to **20 features**:

| Feature | Formula | Interpretation |
|---|---|---|
| `cost_per_reach` | spend / reach | Cost to reach one unique user |
| `reach_rate` | reach / impressions | Audience breadth vs frequency |
| `clicks_per_reach` | clicks / reach | Engagement from unique users |
| `efficiency_score` | Z(CTR) − Z(CPC) − Z(CPM) | Composite performance index |
| `spend_intensity` | spend / max_spend | Normalised budget utilisation |
| `is_active` | spend > 0 | Active vs zero-spend day flag |
| `day_of_week` | 0–6 (Mon–Sun) | Temporal feature |
| `is_weekend` | bool | Weekend flag |
| `rolling_ctr_7d` | 7d rolling mean | Smoothed CTR trend |
| `rolling_cpc_7d` | 7d rolling mean | Smoothed CPC trend |
| `impression_volatility` | 7d rolling std | Impression stability |

> **Zero-spend days** receive an efficiency score penalty below the minimum active-day score, ensuring they are correctly identified as inactive rather than "efficient" (a common clustering artifact when CPC=0).

---

### Stage 2 — ML Classification (`src/clustering.py`)

Three algorithms are combined:

#### KMeans (primary tiers)
- Clusters all days into 4 performance tiers
- Tiers are **ranked by mean efficiency score** after clustering, so tier labels are always meaningful regardless of random initialisation:
  - 💎 **Excellent** — Top efficiency, high CTR, low CPC/CPM
  - 🟢 **Good** — Above-average on most KPIs
  - 🟡 **Average** — Around the median
  - 🔴 **Poor** — Below average or inactive

#### Gaussian Mixture Model (soft classification)
- Probabilistic alternative to KMeans
- Handles non-spherical cluster shapes via full covariance matrices
- Used as a comparison / validation layer alongside KMeans

#### Isolation Forest (anomaly detection)
- Identifies statistically unusual days (10% contamination rate, 200 trees)
- Flags both **negative anomalies** (e.g., sudden CPC spikes, audience saturation) and **positive outliers** (e.g., viral impression surges)
- Anomalies are highlighted on all time-series charts

#### Gradient Boosting Classifier (supervised predictor)
- Trained on KMeans tier labels using all 20 features
- 5-fold stratified cross-validation
- **~90% cross-validated accuracy** — confirms that tiers are structurally coherent and learnable
- Feature importances reveal which KPIs drive tier assignment

---

### Stage 3 — Visualisations (`src/analysis.py`)

| Chart | Description |
|---|---|
| `01_eda_overview.png` | Distribution histograms for all 8 primary KPIs with mean/median lines |
| `02_time_series.png` | 4-panel daily + 7d rolling trends for CPC, CTR, CPM, Impressions |
| `03_correlation_heatmap.png` | Pearson correlation matrix for all numeric KPIs |
| `04_weekday_analysis.png` | Day-of-week breakdown: CPC, CTR, CPM, Impressions, Spend, Efficiency |
| `05_clustering_pca.png` | PCA 2D projection coloured by KMeans and GMM tiers |
| `06_tier_comparison.png` | Multi-metric comparison across all 4 performance tiers + donut chart |
| `07_feature_importance.png` | Top-15 GBM feature importances + cross-val accuracy |
| `08_top_vs_poor.png` | Head-to-head distribution comparison: Excellent vs Poor days |
| `09_efficiency_timeline.png` | Daily efficiency score timeline with tier colours + anomaly markers |
| `11_budget_quadrant.png` | CPC vs CTR quadrant scatter (bubble size = impressions) |
| `12_monthly_summary.png` | Monthly roll-up: Spend, Impressions, CPC, CTR, CPM, Clicks |

---

## 📋 Key Findings (sample — your data will vary)

Based on the included dataset (Jan 12 – Apr 11 2026, 89 days):

- **$2,143 total spend** across 87 active days (2 zero-spend days)
- **CPC range**: $0 – $48 | Median: $3.17 | Days above $5.03 warrant bid review
- **CTR range**: 0 – 4.35% | Overall mean: 1.75%
- **Best day of week**: Wednesday (highest efficiency score)
- **Worst day of week**: Sunday (lowest efficiency score)
- **9 anomalous days** detected — including a high-CPC spike ($48) on Feb 15 and a high-impression surge in early April
- **April trend**: Impressions surged dramatically in early April with improved CPM, suggesting audience expansion or budget increase

---

## 🛠️ Configuration

Edit `src/clustering.py` to change:

```python
# Number of tiers (default: 4)
cluster_kmeans(X_scaled, n_clusters=4)

# Anomaly sensitivity (default: 10% flagged as anomalies)
detect_anomalies(X_scaled, contamination=0.10)
```

Edit `src/features.py` to adjust the **efficiency score formula**:

```python
# Current: equally weights CTR (positive), CPC and CPM (negative)
df["efficiency_score"] = (ctr_z - cpc_z - cpm_z) / 3

# Example: weight CTR more heavily
df["efficiency_score"] = (2*ctr_z - cpc_z - cpm_z) / 4
```

---

## 📦 Dependencies

```
pandas >= 2.0
numpy >= 1.24
scikit-learn >= 1.3
xgboost >= 2.0
lightgbm >= 4.0
matplotlib >= 3.7
scipy >= 1.11
```

Install: `pip install -r requirements.txt`

---

## 📤 Exporting from Meta Ads Manager

To reproduce this export:

1. Open **Meta Ads Manager** → Reports
2. Set date range to last 90 days
3. Breakdown: **Day**
4. Columns: Impressions, Clicks, Amount Spent, Reach, Results, Result Value, CTR, CPC, CPM
5. Export as CSV

---

## 📄 License

MIT License — free to use and adapt for your own ad analytics workflows.

---

*Built with Python 3.11 · scikit-learn · matplotlib · pandas*
