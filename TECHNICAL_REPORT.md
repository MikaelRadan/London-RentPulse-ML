<p align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="85" />
</p>

# 📄 Technical Report — London RentPulse ML

**Engineering and statistical methodology report covering host-disjoint cross-validation, multi-source geospatial feature engineering, a 3-engine GBDT log-space ensemble, multiplicative conformal prediction intervals, counterfactual revenue simulation, Linux cloud runtime hardening, and CI-verified FastAPI deployment.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-FastAPI%20Cloud-10B981?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev)
[![Pytest CI](https://github.com/MikaelRadan/London-RentPulse-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/MikaelRadan/London-RentPulse-ML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SPA-009688?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev/docs)
[![GBDT](https://img.shields.io/badge/Ensemble-XGB%20%2B%20CAT%20%2B%20LGB-9B0E27?style=flat)](#4-modeling-methodology-log-space-calibration--3-engine-simplex-ensemble)
[![Docker](https://img.shields.io/badge/Docker-Port%207860-2496ED?style=flat&logo=docker&logoColor=white)](Dockerfile)

🏠 **Project Overview:** [Back to README.md](README.md)  
🌐 **Live Deployed App:** [https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)  
📘 **Live OpenAPI / Swagger UI:** [https://london-rentpulse-ml.fastapicloud.dev/docs](https://london-rentpulse-ml.fastapicloud.dev/docs)  
🧪 **Automated CI Suite:** [GitHub Actions Workflow (.github/workflows/ci.yml)](.github/workflows/ci.yml) · [Test Suite (tests/test_api.py)](tests/test_api.py)  
🚀 **Application Entry Point:** [FastAPI Service Core (app/api.py)](app/api.py)

---

## 🎯 1. Executive Summary & Engineering Goals

Short-term rental pricing across Greater London combines three structural modeling challenges: **heavy right-tail price skewness** spanning budget rooms to central luxury apartments, **sharp micro-geographic gradients** confounded by commercial tourism density, and **multi-listing host concentration** where naive random splits leak host pricing templates across folds and inflate offline metrics.

**London RentPulse ML** was built across five structured phases under five core design objectives:

1. **Host-Disjoint Validation & Holdout Discipline:** Partition all **58,971 listings** by `host_id` (`GroupKFold`) with fold-isolated preprocessing (`FoldQuantileClipper`) and a **one-time evaluated holdout Test set** (`n = 11,757` listings across `5,761` unseen hosts, `0` host overlap).
2. **Multi-Source Geospatial & Socioeconomic Fusion:** Deterministically join Inside Airbnb listings with official **Metropolitan Police Service (MPS)** 12-month crime records and **Office for National Statistics (ONS)** 2025 borough demographics across all **32 official London boroughs**.
3. **3-Engine GBDT Ensemble & Jensen-Calibrated Dual Estimators:** Blend tuned **XGBoost (`44%`)**, **CatBoost (`36%`)**, and **LightGBM (`20%`)** in log-space (`£108.15` holdout RMSE vs. `£175.77` Dummy and `£113.72` Ridge), paired with a post-`expm1` Jensen calibration scalar ($\alpha = 1.0723$) closely matching log-normal theory ($\exp(\sigma^2 / 2) \approx 1.068$).
4. **Distribution-Free Multiplicative Conformal Intervals:** Calibrate symmetric log-space absolute residuals (`q80 = 0.413`, `q90 = 0.557`) to guarantee strictly positive multiplicative bands with verified **marginal coverage** (**`80.96%`** and **`90.58%`** on the holdout set; **`27/32`** boroughs inside `[85%–95%]`).
5. **Single-Code-Path Serving Parity & Cloud Deployment:** Reuse identical feature transformations (`src/features.py`) across research notebooks and FastAPI serving, verified automatically via **GitHub Actions CI** (**`£0.000000` max drift** across 25 golden Test vectors) and deployed live on **FastAPI Cloud** alongside a portable Docker image.

---

## 🏗️ 2. System Architecture & Layered Design

The repository separates responsibilities across five layers: **Ingestion & Feature Pipeline (`src/`)**, **Serialized Model Artifacts (`models/`)**, **API Serving Layer (`app/api.py`)**, **Interactive Static Frontend (`app/static/`)**, and **Automated CI & Parity Tests (`.github/workflows/ci.yml`, `tests/`)**.

```text
London-RentPulse-ML/
├── .github/workflows/ci.yml               # GitHub Actions CI running pytest on Python 3.13 + libgomp1
├── app/
│   ├── __init__.py                        # Package marker for FastAPI Cloud auto-discovery
│   ├── api.py                             # FastAPI entry point, Linux OpenMP bootstrap, routes & SPA mount
│   └── static/
│       ├── index.html                     # 5-tab dark web dashboard (Map, Studio, What-If, Analytics, Guide)
│       ├── styles.css                     # Dashboard layout & theme styling
│       ├── app.js                         # Leaflet Dark OSM GeoJSON map & Apache ECharts engine
│       └── assets/
│           ├── MR_logo_clean.png          # Brand crest
│           └── screenshots/               # 7 live UI & Swagger API verification captures
├── models/
│   ├── london_rentpulse_champion.joblib   # Serialized 3-engine GBDT ensemble + Stage E feature pipeline
│   ├── borough_context_lookup.json        # Official ONS 2025 & MPS 12m crime lookup for 32 boroughs
│   ├── dashboard_analytics.json           # Precomputed 392.8 KB benchmarks, leaderboard & simplified GeoJSON
│   ├── golden_test_vectors.json           # 25 frozen holdout Test vectors for serving parity verification
│   └── model_card_metadata.json           # Locked CV/Test metrics, simplex weights, quantiles & SHA-256 hash
├── notebooks/
│   └── london_price_crime_ml.ipynb        # 5-phase EDA, ablation, tournament & one-time holdout evaluation
├── src/
│   ├── __init__.py                        # Core ML package marker
│   ├── data_merger.py                     # Deterministic multi-source Airbnb + MPS + ONS ingestion pipeline
│   ├── features.py                        # LondonFeatureEngineer, FoldQuantileClipper, LONDON_LANDMARKS & regexes
│   ├── inference.py                       # RentPulseEngine, conformal intervals & What-If simulator
│   └── build_dashboard_data.py            # Offline deterministic builder for dashboard_analytics.json & GeoJSON
├── tests/
│   └── test_api.py                        # Pytest suite verifying API endpoints, parity, monotonicity & What-If
├── images/                                # 15 EDA, CV, conformal & explainability figures
├── .python-version                        # Pins Python 3.13 for FastAPI Cloud uv builder & binary wheels
├── .dockerignore                          # Excludes .venv/, data/, notebooks/ & caches from container builds
├── .gitignore                             # Keeps repository lightweight by excluding raw datasets & .venv/
├── Dockerfile                             # Python 3.13-slim container with libgomp1 (port 7860)
├── requirements.txt                       # Exact version-pinned dependencies (fastapi[standard])
├── README.md                              # Project overview, live links & quickstart
└── TECHNICAL_REPORT.md                    # Deep-dive engineering & statistical report (this document)
```

### 🔄 Request & Inference Data Flow Pipeline

```text
Client Request (5-Tab Browser SPA  •  Swagger UI /docs  •  External REST Client)
                                      │
                                      ▼
               FastAPI Core (app/api.py + Pydantic v2 Schema Validation)
   ├──▶ GET  /health, /model-info  ──► Runtime Readiness & SHA-256 Model Card Metadata
   ├──▶ GET  /boroughs, /analytics ──► Precomputed 392.8 KB Cache (32 Boroughs + GeoJSON)
   ├──▶ POST /predict              ──► RentPulseEngine (src/inference.py)
   │                                     ├─ 1. Auto ONS 2025 & MPS 12m Borough Lookup
   │                                     ├─ 2. LondonFeatureEngineer (115 Stage E Features)
   │                                     ├─ 3. Log-Space Simplex: 0.44 XGB + 0.36 CAT + 0.20 LGB
   │                                     └─ 4. Median + Jensen Mean (α=1.0723) + PI80/PI90 + Guardrail
   └──▶ POST /what-if              ──► Counterfactual Mutator ──► Full Re-Scoring Pipeline
                                                                        │
                                                                        ▼
                                          JSON Payload / Real-Time Leaflet & ECharts Dashboard
```

---

## 🗄️ 3. Multi-Source Geospatial Data Engineering & Validation Protocol

### 3.1 Multi-Source Fusion & The Crime–Price Paradox (`src/data_merger.py`)

Airbnb listing fields alone omit neighborhood-scale urban dynamics. `src/data_merger.py` deterministically fuses three London datasets across all **32 official London boroughs**:

| Data Source | Granularity | Engineered Signals & Integration Role |
| :--- | :--- | :--- |
| **Inside Airbnb (London)** | Listing-level (`n = 58,971`) | Coordinates, room/property taxonomy, capacity, parsed bathroom strings, raw amenity lists, booking bounds |
| **Metropolitan Police Service (MPS)** | Borough-level (12-month rolling) | Total recorded offences (`crime_total_12m`), category-level crime density & per-capita risk metrics |
| **Office for National Statistics (ONS)** | Borough-level (2025) | Mid-year population (`population_2025`), residential density & demographic scaling denominators |

Raw borough-level correlation exhibits a classic urban confounding pattern — **the Crime–Price Paradox**: recorded crime volume correlates *positively* with nightly rental rates (for example, **Westminster** pairs `#2` highest 1-bed benchmark pricing at **`£195/night`** with **`74,446`** annual MPS offences). High commercial footfall, nightlife, and central tourism act as a shared confounder. Conditioning tree splits on explicit spatial landmark distances (`dist_west_end_soho_km`, City, Canary Wharf, Heathrow) allows the ensemble to separate central accessibility premiums from localized neighborhood risk.

<p align="center">
  <img src="images/02_crime_price_paradox_32_boroughs.png" alt="Crime Price Paradox across 32 London Boroughs" width="95%" />
</p>

### 3.2 Host-Disjoint Partitioning & Fold-Isolated Preprocessing

Professional property managers routinely operate dozens of near-identical units under a single `host_id`. Random row-level splitting allows identical host pricing formulas to appear in both training and validation folds. To prevent host-level data leakage:

- **Host-Disjoint `GroupKFold` (`host_id`):** All `58,971` listings are partitioned exclusively along host boundaries into a 5-Fold CV development set (`n = 47,214`) and a held-out Test set (`n = 11,757` across `5,761` unseen hosts; **`0` host overlap**).
- **One-Time Holdout Evaluation Protocol:** Every feature ablation decision, model hyperparameter, simplex weight, Jensen calibration scalar, and conformal quantile is locked strictly on out-of-fold (OOF) CV predictions before evaluating the holdout Test set once.
- **Fold-Isolated Clipping (`FoldQuantileClipper`):** Outlier winsorization bounds are learned inside each training fold only (`src/features.py`), preventing validation feature distribution leakage.

<p align="center">
  <img src="images/05_host_concentration_and_feature_correlations.png" alt="Host Concentration and Feature Correlations" width="95%" />
</p>

### 3.3 Five-Stage Feature Ablation (`Stage E` · 115 Locked Features)

All feature engineering resides in a single reusable transformer (`LondonFeatureEngineer` in `src/features.py`) so notebook experiments and FastAPI serving execute identical transformations. Features were promoted across five incremental `GroupKFold` ablation stages (`Stage A → Stage E`), which also provides our cleanest group-level measure of incremental feature value:

| Feature Domain | Count | Engineered Signals & Domain Rationale |
| :--- | :---: | :--- |
| **Size & Capacity** | 15 | `accommodates`, `bedrooms`, `beds`, parsed `bathrooms_parsed`, density ratios (`guests_per_bedroom`, `beds_per_guest`), and interaction `entire_home_x_accommodates` |
| **Spatial & Landmarks** | 14 | Haversine distances to `LONDON_LANDMARKS` (West End/Soho, City of London, Canary Wharf, Heathrow, transit anchors), radial centrality & coordinate projections |
| **Room & Property** | 22 | `is_entire_home`, `is_shared_bath`, private/shared/hotel room indicators, and grouped property taxonomy encodings |
| **Amenities & Luxury** | 16 | Regex-extracted `AMENITY_PATTERNS` flags (Air Conditioning, Dishwasher, Gym, Elevator, Balcony, Dedicated Workspace, Parking), total `amenity_count` & composite `luxury_amenity_score` |
| **MPS Crime & ONS** | 12 | Borough crime totals, per-capita normalized crime rates, ONS 2025 population context & auto-enriched lookup features (`models/borough_context_lookup.json`) |
| **Booking & Host** | 4 | `minimum_nights`, `maximum_nights`, stay-flexibility ratios & log-transformed night bounds |
| **Borough One-Hot** | 32 | Explicit indicator matrix covering all 32 official London boroughs |
| **Total (`Stage E`)** | **115** | Locked feature contract validated via `models/model_card_metadata.json` |

<p align="center">
  <img src="images/06_feature_ablation_5stage_cv.png" alt="5-Stage Feature Ablation on GroupKFold CV" width="95%" />
</p>

---

## 🤖 4. Modeling Methodology, Log-Space Calibration & 3-Engine Simplex Ensemble

### 4.1 Log-Space Target Optimization & Post-`expm1` Jensen Calibration

Nightly London rental rates span more than two orders of magnitude with strong right-tail skewness. Optimizing raw GBP squared error forces tree splits to chase extreme luxury outliers at the expense of mass-market accuracy.

All candidate models train on the variance-stabilized log target $z = \ln(1 + y)$ and invert back to GBP via:

$$
\hat{y}_{\text{median}}(x) = \exp\!\big(\hat{z}(x)\big) - 1
$$

Under approximately symmetric log-space residuals, $\hat{y}_{\text{median}}$ estimates the conditional **median** nightly rate — well-suited for competitive listing positioning and minimizing RMSLE/MAE. However, by **Jensen's inequality**, $\mathbb{E}[\exp(Z)] \ge \exp(\mathbb{E}[Z])$, meaning raw back-transformation systematically underestimates expected mean revenue. We therefore fit a post-`expm1` multiplicative calibration scalar **$\alpha = 1.0723$** strictly on OOF CV predictions to expose a dual **Calibrated Mean** estimator:

$$
\hat{y}_{\text{mean}}(x) = \alpha \cdot \hat{y}_{\text{median}}(x), \qquad \alpha = 1.0723
$$

**Theoretical Sanity Check:** Under log-normal residuals with standard deviation $\sigma$, the analytical Jensen bias correction is $\exp(\sigma^2 / 2)$. Substituting the champion's holdout `RMSLE = 0.3626` yields:

$$
\exp\!\left(\frac{0.3626^2}{2}\right) = \exp(0.0657) \approx 1.0680
$$

The close alignment between the empirically fitted OOF scalar ($\alpha = 1.0723$) and the theoretical log-normal correction ($1.0680$) confirms that residual skewness behaves consistently with log-normal theory rather than ad-hoc overfitting.

### 4.2 11-Family Tournament & 3-Engine Simplex Blending

After benchmarking 11 modeling families (Dummy baseline, Ridge/ElasticNet, Random Forest, ExtraTrees, HistGradientBoosting, and tuned GBDT libraries) under identical 5-Fold host-grouped splits, the top three gradient boosting engines were blended via constrained simplex optimization on OOF log predictions:

$$
\hat{z}_{\text{ens}}(x) = 0.44\,\hat{z}_{\text{XGB}}(x) + 0.36\,\hat{z}_{\text{CAT}}(x) + 0.20\,\hat{z}_{\text{LGB}}(x)
$$

- **XGBoost (`44%` — `Lossguide63`):** Histogram leaf-wise tree growth with strong L2 leaf regularization.
- **CatBoost (`36%` — `DeepDepth8`):** Oblivious (symmetric) decision trees that act as structural regularizers against high-order interaction noise.
- **LightGBM (`20%` — `SlowReg63`):** Low-learning-rate regularized leaf-wise boosting contributing complementary split boundaries.

### 4.3 One-Time Holdout Evaluation (`n = 11,757` Unseen Hosts)

| Rank | Model Architecture | Family | 5-Fold CV RMSE | Holdout Test RMSE | CV → Test Gap | Role |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Ensemble: Weighted GBDT (Log)** | **Ensemble** | **£116.62** | **£108.15** | **-£8.47** | **CHAMPION (`-38.5%` vs Dummy Test)** |
| #2 | LightGBM (`SlowReg63 Tuned`) | Boosting (Tuned) | £116.90 | £108.33 | -£8.57 | Simplex Member (`20%`) |
| #3 | XGBoost (`Lossguide63 Tuned`) | Boosting (Tuned) | £116.80 | £108.45 | -£8.35 | Simplex Member (`44%`) |
| #4 | Ensemble + Mean Calib (`α=1.0723`) | Ensemble (Calib) | £115.34 | £108.45 | -£6.89 | Expected Revenue (`R² = 0.6038`) |
| #5 | CatBoost (`DeepDepth8 Tuned`) | Boosting (Tuned) | £117.06 | £108.58 | -£8.48 | Simplex Member (`36%`) |
| #6 | Ridge (`L2, alpha=10`) | Linear | £123.34 | £113.72 | -£9.62 | Linear Benchmark |
| #7 | Dummy (Median Baseline) | Baseline | £193.61 | £175.77 | -£17.84 | Floor Baseline |

> [!NOTE]
> **Correct Interpretation of the CV → Test RMSE Drop:** Lower absolute RMSE on the holdout set does **not** prove the absence of leakage or superior out-of-sample generalization on its own. Notice that even the **Dummy (Median Baseline)** drops by **`-£17.84`** (`£193.61` CV → `£175.77` Test). Because RMSE is highly sensitive to extreme right-tail outliers, this uniform shift across all models indicates that the `5,761` held-out hosts exhibit a slightly lighter upper price tail than the CV development split. The genuine generalization evidence is that the **model rank ordering** and **relative error reduction over Ridge and Dummy** hold consistently on unseen hosts (`-38.5%` RMSE vs. Dummy on Test, matching `-39.8%` on CV).

**Champion Holdout Error Profile:**
- **RMSE:** `£108.15` | **MAE:** `£57.09` | **Median Abs Error (`P50`):** `£30.40`
- **RMSLE:** `0.3626` | **$R^2$:** `0.6059`
- **Relative Accuracy Corridors:** **`58.5%`** within `±25%` · **`72.6%`** within `±35%` · **`86.3%`** within `±50%`

<p align="center">
  <img src="images/11_test_set_unsealing_and_generalization.png" alt="Holdout Test Unsealing and Model Comparison" width="95%" />
</p>

---

## 🛡️ 5. Distribution-Free Multiplicative Conformal Uncertainty

Fixed additive error intervals ($\hat{y} \pm q$) perform poorly on skewed real estate prices: a flat `±£120` band produces nonsensical negative lower bounds for a `£65` private room while severely under-covering a `£600` central flat.

Instead, we calibrate **distribution-free multiplicative conformal intervals** in log-space. From host-disjoint OOF absolute log-residuals $r_i = \big|\ln(1 + y_i) - \hat{z}_i\big|$, we extract exact empirical quantiles **`q80 = 0.413`** and **`q90 = 0.557`**. For any incoming property $x$, the strictly positive conformal interval is computed deterministically as:

$$
\text{PI}_{1-\alpha}(x) = \Big[\max\!\big(0,\;\exp(\hat{z}(x) - q_{1-\alpha}) - 1\big),\;\; \exp(\hat{z}(x) + q_{1-\alpha}) - 1\Big]
$$

### Exact Interval Width & Scope of Guarantee

Because $q_{1-\alpha}$ is **constant in log-space** across all inputs, these intervals are **multiplicative (not locally heteroscedastic / adaptive)** and provide finite-sample **marginal coverage** under exchangeability:
- **80% Interval (`q80 = 0.413`):** Multiplies $\hat{y} + 1$ by **`[0.66×, 1.51×]`** (e.g., around a `£100` median prediction, the 80% band spans roughly **`£66 – £152`**).
- **90% Interval (`q90 = 0.557`):** Multiplies $\hat{y} + 1$ by **`[0.57×, 1.75×]`** (e.g., around a `£100` median prediction, the 90% band spans roughly **`£57 – £175`**).

These bands are intentionally wide because they honestly reflect the residual variance (`RMSLE = 0.3626`) of unobserved listing attributes such as interior aesthetics, view quality, and exact micro-street appeal.

### Holdout Coverage Audit Stratified by Predicted Price Tier ($\hat{y}$)

To avoid post-outcome selection bias, holdout listings (`n = 11,757`) are stratified strictly by **predicted median price ($\hat{y}_{\text{median}}$)** rather than realized target price ($y$):

| Predicted Price Tier ($\hat{y}_{\text{median}}$) | Holdout `n` | 80% PI Coverage | Median 80% Width | 90% PI Coverage | Median 90% Width | Drift vs. 90% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Budget (`≤ £100`)** | 3,128 | 80.72% | £63.9 | 90.35% | £88.1 | `+0.35 pp` |
| **Mid-Range (`£100 – £175`)** | 2,975 | 78.89% | £118.6 | 88.74% | £163.6 | `-1.26 pp` |
| **Upper-Mid (`£175 – £300`)** | 3,639 | 83.35% | £190.9 | 92.22% | £263.2 | `+2.22 pp` |
| **Luxury (`> £300`)** | 2,015 | 80.05% | £332.4 | 90.72% | £458.3 | `+0.72 pp` |
| **Overall Marginal Coverage** | **11,757** | **80.96%** | **£144.8** | **90.58%** | **£199.7** | **`+0.58 pp`** |

> [!NOTE]
> **Diagnostic Takeaway:** Conditioning on predicted tiers ($\hat{y}$) yields stable 90% coverage across the entire London price spectrum (**`3.5 pp` max–min tier spread**, from `88.74%` to `92.22%`), while making the practical width trade-off transparent (`£88.1` median width for Budget vs. `£458.3` for Luxury). Upgrading to Conformalized Quantile Regression (CQR) remains a natural future step for tighter locally adaptive bands.

<p align="center">
  <img src="images/10_conformal_prediction_intervals.png" alt="Multiplicative Conformal Prediction Intervals" width="95%" />
</p>

---

## 🧠 6. Explainability, Counterfactual Simulation & Spatial Fairness Audit

### 6.1 Domain-Level Permutation Importance & Collinearity Caveat

Because native tree split gain biases toward high-cardinality continuous features, we evaluate **out-of-sample permutation degradation** ($\Delta\text{RMSLE}$ and $\Delta\text{RMSE}$) on all `11,757` unseen-host holdout listings, prioritizing **domain-level grouped permutation** alongside the **5-stage feature ablation (`Stage A → Stage E`)**:

| Feature Domain (Grouped Permutation) | Features | Native Gain Share | Out-of-Sample ΔRMSLE | Out-of-Sample ΔRMSE (£) |
| :--- | :---: | :---: | :---: | :---: |
| **Size & Capacity** | 15 | 35.41% | **+0.2746** | **+£52.8** |
| **Spatial & Landmarks** | 14 | 11.05% | +0.0701 | +£17.7 |
| **Room & Property** | 22 | 34.67% | +0.0650 | +£7.4 |
| **Amenities & Luxury** | 16 | 8.71% | +0.0327 | +£5.7 |
| **MPS Crime & ONS** | 12 | 6.19% | +0.0154 | +£5.2 |
| **Booking & Host** | 4 | 2.46% | +0.0125 | +£1.9 |
| **Borough One-Hot** | 32 | 1.50% | +0.0001 | +£0.1 |

> [!NOTE]
> **Interpreting Correlated Predictors Under Permutation:** Standard permutation importance understates the contribution of features whose information is redundantly encoded elsewhere. Specifically:
> 1. **Borough One-Hot (`+0.0001`) vs. MPS Crime / ONS / Coordinates:** Because MPS crime totals and ONS 2025 population values are constant within each borough, they uniquely identify borough membership. Permuting `Borough One-Hot` alone yields near-zero degradation because borough identity remains recoverable from coordinates and MPS/ONS columns — this indicates **collinear redundancy**, not geographic irrelevance.
> 2. **Individual Feature Ranks (`entire_home_x_accommodates` vs. `accommodates`):** Similarly, single-column permutation ranks (`entire_home_x_accommodates` `+0.0415`, `accommodates` `+0.0306`, `bedrooms` `+0.0289`) split shared capacity signal across correlated columns. Domain-grouped permutation (`Size & Capacity +0.2746`) and Stage A→E ablation CV are therefore the primary attribution evidence. Cross-model rank stability remains high across distinct GBDT families (`LightGBM–CatBoost Spearman r = 0.957`).

<p align="center">
  <img src="images/14_global_explainability_and_permutation_importance.png" alt="Global Explainability and Permutation Importance" width="95%" />
</p>

### 6.2 32-Borough Spatial Equity & Subgroup Safety Guardrails

- **Borough-Level Coverage:** Across all 32 official London boroughs, **27 / 32** achieve 90% conformal coverage inside `[85%–95%]` (**median borough coverage `90.3%`**, **median borough RMSLE `0.3538`**).
- **Subgroup Audit & Operational Guardrail:**

| Room Segment | Holdout `n` | Median Price | Holdout Test RMSE | Serving Policy |
| :--- | :---: | :---: | :---: | :--- |
| **Entire home/apt** | 7,703 | £217.6 | £120.96 | Core serving segment |
| **Private room** | 4,000 | £79.2 | £72.77 | Core serving segment |
| **Shared room** | 39 | £48.5 | £49.65 | Low-volume niche segment |
| **Hotel room** | 15 | £249.0 | £486.22 | **Automatic `Model Advisory` warning banner in API & UI** |

<p align="center">
  <img src="images/13_geographic_and_subgroup_fairness.png" alt="Geographic and Subgroup Fairness across 32 Boroughs" width="95%" />
</p>

### 6.3 End-to-End Counterfactual Revenue Simulator (`POST /what-if`)

Rather than approximating property upgrades with static linear coefficients that ignore non-linear tree interactions, `RentPulseEngine.simulate_what_if()` mutates the raw listing configuration (adding Air Conditioning, adding a Luxury Amenity Bundle, expanding `+1 Bedroom & +2 Guests`, or relaxing `minimum_nights`) and re-executes the full 115-feature Stage E pipeline through all three GBDT models. Nightly deltas are projected consistently across **Monthly (`× 20 booked nights`)** and **Annual (`× 240 booked nights`, ~66% occupancy)** views. These estimates reflect conditional market associations, not causal treatment effects.

<p align="center">
  <img src="images/15_local_shapley_and_counterfactual_pricing.png" alt="Local Shapley and Counterfactual Pricing" width="95%" />
</p>

### 6.4 Live Forensics Interface Verification

All holdout metrics, 7-domain permutation importances, conformal charts, and leaderboard rankings are served from `GET /analytics` inside the live **Analytics & Forensics** module:

<p align="center">
  <img src="app/static/assets/screenshots/04_analytics_forensics.png" alt="Live Analytics Forensics & Conformal Calibration" width="95%" />
</p>

<p align="center">
  <img src="app/static/assets/screenshots/05_analytics_leaderboard.png" alt="Live Top-10 Predictors & Holdout Leaderboard" width="95%" />
</p>

---

## 🧪 7. Automated CI Verification, OpenAPI Contract & Cloud Runtime Hardening

### 7.1 Automated GitHub Actions CI & Serving Parity (`tests/test_api.py`)

To prevent **training-serving skew** across code or dependency changes, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `pytest -v` automatically on every push and pull request to `main` using `ubuntu-latest`, Python `3.13`, and `libgomp1`:

| Test Function | Verified System & Numerical Guarantees |
| :--- | :--- |
| `test_health_and_boroughs` | Confirms `/health` service readiness (`115` Stage E features, `32` official London boroughs) and validates `/boroughs` coordinate payloads |
| `test_golden_vectors_exact_parity` | Replays **25 frozen holdout Test vectors** (`models/golden_test_vectors.json`) through live `POST /predict` and asserts **exact numerical parity (`£0.000000` max drift)** against offline notebook outputs |
| `test_predict_monotonicity_and_what_if` | Verifies economic sanity constraints and valid conformal ordering (`PI90_lo ≤ PI80_lo ≤ Median ≤ PI80_hi ≤ PI90_hi`) plus end-to-end `POST /what-if` counterfactual execution |

### 7.2 Cloud Deployment & Linux Runtime Hardening (FastAPI Cloud)

Deploying a multi-engine GBDT stack (`XGBoost + CatBoost + LightGBM`) onto a managed, minimal Linux PaaS (`https://london-rentpulse-ml.fastapicloud.dev`) surfaced four concrete runtime issues that were diagnosed from container build/startup logs and fixed in source control:

| Cloud Deployment Boundary | Root Cause Observed in Container Logs | Engineering Fix |
| :--- | :--- | :--- |
| **Python Interpreter Drift** | `uv` builder defaulted to `CPython 3.15.2`, where `catboost==1.2.10` lacked prebuilt Linux wheels and triggered a failing `CMake`/`Ninja` source build | Added `.python-version` (`3.13`) in repository root to pin `CPython 3.13` matching the serialization environment |
| **Managed CLI Entrypoint** | FastAPI Cloud executes `fastapi run`; base `fastapi` package omitted `fastapi-cli` (`RuntimeError: install fastapi[standard]`) | Upgraded `requirements.txt` to `fastapi[standard]==0.165.0` while keeping all ML package versions pinned |
| **Package Discovery & `sys.path`** | Without package markers, `fastapi run` resolved `/app/app` as working root, causing `ModuleNotFoundError: No module named 'src'` | Added `app/__init__.py` and `src/__init__.py` alongside a deterministic `_ROOT_DIR` `sys.path` guard in `app/api.py` |
| **Missing System OpenMP (`libgomp.so.1`)** | Minimal Linux container lacked system `libgomp1`, causing `OSError: libgomp.so.1` when unpickling `LightGBM` inside `RentPulseEngine()` | Configured `LD_LIBRARY_PATH=/tmp` and implemented `_ensure_libgomp()` in `app/api.py` to symlink the `libgomp` shared object bundled inside `scikit-learn` to `/tmp/libgomp.so.1` prior to model import |

### 7.3 Live OpenAPI 3.1 Contract & Serving Design Choices

The deployed API exposes Pydantic v2 schemas and interactive try-it-out endpoints at [https://london-rentpulse-ml.fastapicloud.dev/docs](https://london-rentpulse-ml.fastapicloud.dev/docs):

<p align="center">
  <img src="app/static/assets/screenshots/07_api_swagger_docs.png" alt="Live FastAPI OpenAPI 3.1 Swagger UI" width="95%" />
</p>

- **Precomputed Dashboard Cache (`src/build_dashboard_data.py`):** Offline-scores all 32 boroughs across 3 standardized benchmarks (`Private Room`, `1-Bed Flat`, `3-Bed Luxury`) and simplifies GeoJSON polygon geometries into a single `392.8 KB` `models/dashboard_analytics.json` file for fast map loading.
- **Exact Dependency Pinning (`requirements.txt`):** Runtime packages (`fastapi[standard]==0.165.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `pandas==3.1.2`, `numpy==2.5.5`, `joblib==1.6.0`) are pinned to the exact serialization environment of `london_rentpulse_champion.joblib`.
- **Zero-Build Static SPA (`app/static/`):** Vanilla HTML5/CSS3/JS with Leaflet Dark OSM and Apache ECharts avoids a separate Node.js build pipeline and keeps the Docker image compact.

---

## ⚠️ 8. Trade-offs, Limitations & Future Engineering Roadmap

> [!IMPORTANT]
> **Deployed Portfolio App vs. Full MLOps Production Stack:** While live on **FastAPI Cloud** (`https://london-rentpulse-ml.fastapicloud.dev`) and packaged in a portable `python:3.13-slim` `Dockerfile` (port `7860`, with `libgomp1`), this system does not currently include automated drift monitoring, scheduled retraining pipelines, or DVC/MLflow dataset versioning. Those components would be required before operating as an automated commercial pricing service.

Additional modeling limitations and concrete next steps:

1. **Cross-Sectional Snapshot vs. Calendar Seasonality:** Inside Airbnb captures cross-sectional nightly rates rather than dynamic 365-day seasonal yield curves (summer peaks, major events, holidays). Ingesting forward calendar series would enable date-conditioned dynamic pricing.
2. **Locally Adaptive Conformal Calibration:** Upgrading from constant log-space quantiles (`q80`, `q90`) to **Conformalized Quantile Regression (CQR)** or residual-variance-normalized conformal scores would allow interval widths to narrow for homogeneous segments and widen only for high-variance listings, while auditing conditional coverage strictly on predicted $\hat{y}$ tiers.
3. **Multimodal Unobserved Signals:** Structured capacity, coordinates, and regex-parsed amenities leave interior design aesthetics, photography quality, and review sentiment unobserved. Fusing vision/NLP embeddings is a direct path to narrowing residual variance (`RMSLE`).
4. **Dedicated Boutique Hotel Modeling (`Hotel room` Segment):** With `n = 15` holdout instances and high pricing dispersion (`RMSE £486.22`), boutique hotel inventory behaves structurally differently from residential rentals. The current system flags every `Hotel room` query with an automatic **`Model Advisory`** banner; a commercial rollout should isolate hotel inventory into a dedicated model or upstream filter.
5. **Observational vs. Causal Uplifts (`POST /what-if`):** Counterfactual upgrade simulations reflect conditional associations learned across `58,971` observational listings rather than randomized experiments and should be evaluated alongside renovation capital costs.

---

## 📜 9. License & Data Attribution

- **Source Code:** MIT License.
- **Inside Airbnb:** Listing data sourced from [Inside Airbnb](https://insideairbnb.com/) under Creative Commons CC0 1.0 Public Domain Dedication (attribution provided).
- **MPS & ONS Public Data:** Contains public sector information from the **Metropolitan Police Service (MPS)** and **Office for National Statistics (ONS)** licensed under the **Open Government Licence v3.0 (OGL v3.0)**.

---

<div align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="52" />
  <p>Technical Documentation by <strong><a href="https://github.com/MikaelRadan">Mikael Radan</a></strong></p>
</div>