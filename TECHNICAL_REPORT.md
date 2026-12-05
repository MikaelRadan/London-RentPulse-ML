<p align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="85" />
</p>

# 📄 Technical Report — London RentPulse ML

**Deep-dive engineering documentation covering the zero-leakage host-grouped ML pipeline, 3-engine GBDT simplex ensemble, distribution-free multiplicative conformal uncertainty, end-to-end counterfactual revenue simulation, Linux cloud runtime hardening, and bit-for-bit verified FastAPI production architecture.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-FastAPI%20Cloud-10B981?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SPA-009688?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev/docs)
[![GBDT](https://img.shields.io/badge/Ensemble-XGB%20%2B%20CAT%20%2B%20LGB-9B0E27?style=flat)](#4-modeling-methodology-log-space-calibration--3-engine-simplex-ensemble)
[![Conformal](https://img.shields.io/badge/Conformal%20PI-90.6%25%20Verified-2E739B?style=flat)](#5-distribution-free-multiplicative-conformal-uncertainty)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20Exact%20Parity-10B981?style=flat&logo=pytest&logoColor=white)](tests/test_api.py)
[![Docker](https://img.shields.io/badge/Docker-Port%207860-2496ED?style=flat&logo=docker&logoColor=white)](Dockerfile)

🏠 **Project Overview:** [Back to `README.md`](README.md)  
🌐 **Live Production App:** [https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)  
📘 **Live OpenAPI / Swagger UI:** [https://london-rentpulse-ml.fastapicloud.dev/docs](https://london-rentpulse-ml.fastapicloud.dev/docs)  
🧪 **Automated Verification:** [End-to-End Parity Test Suite (`tests/test_api.py`)](tests/test_api.py)  
🚀 **Application Entry Point:** [FastAPI Production Core (`app/api.py`)](app/api.py)

---

## 🎯 1. Executive Summary & Engineering Goals

Short-term rental pricing across Greater London combines three hard machine learning challenges simultaneously: **heavy right-tail price skewness** spanning budget rooms to ultra-luxury central apartments, **sharp micro-geographic gradients** confounded by commercial tourism density, and **multi-listing host concentration** where naive random splits leak host pricing templates across folds and inflate offline accuracy.

**London RentPulse ML** was engineered end-to-end across five disciplined phases to unify rigorous statistical modeling with production software engineering under five core architectural goals:

1. **Zero-Leakage Host-Disjoint Validation:** Partition all **58,971 listings** strictly by `host_id` (`GroupKFold`) with fold-isolated preprocessing (`FoldQuantileClipper`) and a **one-time unsealed holdout Test audit** (`n = 11,757` listings across `5,761` unseen hosts, `0` host overlap).
2. **Multi-Source Geospatial & Socioeconomic Fusion:** Deterministically enrich Inside Airbnb listings with official **Metropolitan Police Service (MPS)** 12-month crime records and **Office for National Statistics (ONS)** 2025 borough demographics across all **32 official London boroughs**.
3. **Orthogonal 3-Engine GBDT Ensemble & Dual Estimators:** Blend tuned **XGBoost (`44%`)**, **CatBoost (`36%`)**, and **LightGBM (`20%`)** in log-space (`£108.15` Sealed Test RMSE, `-38.3%` vs. baseline), paired with a post-`expm1` Jensen mean scalar (`α = 1.0723`) for expected-revenue forecasting.
4. **Distribution-Free Multiplicative Conformal Uncertainty:** Calibrate log-space absolute residuals (`q80 = 0.413`, `q90 = 0.557`) so prediction intervals stay strictly positive and scale proportionally from Budget to Luxury tiers (**`80.96%`** / **`90.58%`** verified Test coverage; **`27/32`** boroughs inside `[85%–95%]`).
5. **Single-Code-Path Production Parity & Live Cloud Runtime:** Share identical feature engineering (`src/features.py`) between research notebooks and FastAPI serving, verified bit-for-bit (**`£0.000000` max drift** across 25 sealed golden vectors), deployed live on **FastAPI Cloud** with Linux OpenMP runtime hardening, and packaged in a slim Docker container.

---

## 🏗️ 2. System Architecture & Layered Design

The codebase enforces strict separation of concerns across five modular layers: **Ingestion & Feature Pipeline (`src/`)**, **Immutable Model Artifacts (`models/`)**, **API Serving Layer (`app/api.py`)**, **Zero-Build Interactive Frontend (`app/static/`)**, and **Parity Verification (`tests/`)**.

```text
London-RentPulse-ML/
├── app/
│   ├── __init__.py                        # Python package marker for FastAPI Cloud auto-discovery
│   ├── api.py                             # FastAPI entry point, Linux OpenMP bootstrap, routes & SPA mount
│   └── static/
│       ├── index.html                     # 5-tab dark Obsidian-Crimson SPA (Map, Studio, What-If, Analytics, Guide)
│       ├── styles.css                     # Glassmorphism, cursor spotlight & ROG crimson-teal-ochre-steel theme
│       ├── app.js                         # Leaflet Dark OSM GeoJSON choropleth & Apache ECharts engine
│       └── assets/
│           ├── MR_logo_clean.png          # High-resolution MR branding crest
│           └── screenshots/               # 7 live production UI & Swagger API verification captures
├── models/
│   ├── london_rentpulse_champion.joblib   # Serialized 3-engine GBDT ensemble + Stage E feature pipeline
│   ├── borough_context_lookup.json        # Official ONS 2025 & MPS 12m crime lookup for 32 boroughs
│   ├── dashboard_analytics.json           # Precomputed 392.8 KB benchmarks, leaderboard & simplified GeoJSON
│   ├── golden_test_vectors.json           # 25 frozen sealed Test vectors for bit-for-bit parity verification
│   └── model_card_metadata.json           # Locked CV/Test metrics, simplex weights, quantiles & SHA-256 lock
├── notebooks/
│   └── london_price_crime_ml.ipynb        # Complete 5-phase EDA, ablation, tournament & one-time unsealing audit
├── src/
│   ├── __init__.py                        # Core ML package marker
│   ├── data_merger.py                     # Deterministic multi-source Airbnb + MPS + ONS ingestion pipeline
│   ├── features.py                        # LondonFeatureEngineer, FoldQuantileClipper, LONDON_LANDMARKS & regexes
│   ├── inference.py                       # Production RentPulseEngine, conformal intervals & What-If simulator
│   └── build_dashboard_data.py            # Offline deterministic builder for dashboard_analytics.json & GeoJSON
├── tests/
│   └── test_api.py                        # Automated pytest suite verifying API, parity, monotonicity & What-If
├── images/                                # 15 publication-grade EDA, CV, conformal & explainability figures
├── .python-version                        # Pins Python 3.13 for FastAPI Cloud uv builder & binary wheels
├── .dockerignore                          # Excludes .venv/, data/, notebooks/ & caches from container builds
├── .gitignore                             # Keeps GitHub repo lean by excluding raw datasets & .venv/
├── Dockerfile                             # Python 3.13-slim production container with libgomp1 (port 7860)
├── requirements.txt                       # Exact version-pinned dependencies (fastapi[standard])
├── README.md                              # Project overview, live links & visual tour
└── TECHNICAL_REPORT.md                    # Deep-dive engineering report (this document)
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
                                          JSON Payload / Real-Time Leaflet & ECharts Studio
```

---

## 🗄️ 3. Multi-Source Geospatial Data Engineering & Anti-Leakage Protocol

### 3.1 Multi-Source Fusion & The Crime–Price Paradox (`src/data_merger.py`)

Airbnb listing fields alone omit neighborhood-scale urban dynamics. `src/data_merger.py` deterministically fuses three authoritative London datasets across all **32 official London boroughs**:

| Data Source | Granularity | Engineered Signals & Integration Role |
| :--- | :--- | :--- |
| **Inside Airbnb (London)** | Listing-level (`n = 58,971`) | Coordinates, room/property taxonomy, capacity, parsed bathroom strings, raw amenity lists, booking bounds |
| **Metropolitan Police Service (MPS)** | Borough-level (12-month rolling) | Total recorded offences (`crime_total_12m`), category-level crime density & per-capita risk metrics |
| **Office for National Statistics (ONS)** | Borough-level (2025) | Mid-year population (`population_2025`), residential density & demographic scaling denominators |

Raw borough-level correlation reveals a classic urban confounding phenomenon — **the Crime–Price Paradox**: recorded crime volume correlates *positively* with nightly rental rates (for example, **Westminster** pairs `#2` highest 1-bed benchmark pricing at **`£195/night`** with **`74,446`** annual MPS offences). High commercial footfall, nightlife, and central tourism act as a shared confounder. Conditioning the ensemble on explicit spatial landmark distances (`dist_west_end_soho_km`, City, Canary Wharf, Heathrow) allows the trees to separate central accessibility premiums from localized neighborhood risk.

<p align="center">
  <img src="images/02_crime_price_paradox_32_boroughs.png" alt="Crime Price Paradox across 32 London Boroughs" width="95%" />
</p>

### 3.2 Host-Disjoint Partitioning & Fold-Isolated Preprocessing

Professional property managers routinely operate dozens of near-identical units under a single `host_id`. Random row-level splitting allows identical host pricing formulas to appear in both train and validation folds. To guarantee honest generalization:

- **Strict `GroupKFold` by `host_id`:** All `58,971` listings are partitioned exclusively along host boundaries into a 5-Fold CV development set (`n = 47,214`) and a sealed holdout Test set (`n = 11,757` across `5,761` completely unseen hosts; **`0` host overlap**).
- **One-Time Unsealing Protocol:** Every feature ablation decision, model hyperparameter, simplex weight, Jensen calibration scalar, and conformal quantile is locked strictly on out-of-fold (OOF) CV predictions before touching the sealed Test set once.
- **Fold-Isolated Clipping (`FoldQuantileClipper`):** Outlier winsorization bounds are learned inside each training fold only (`src/features.py`), preventing validation target/feature distribution leakage.

<p align="center">
  <img src="images/05_host_concentration_and_feature_correlations.png" alt="Host Concentration and Feature Correlations" width="95%" />
</p>

### 3.3 Five-Stage Feature Ablation (`Stage E` · 115 Locked Features)

All feature engineering resides in a single reusable transformer (`LondonFeatureEngineer` in `src/features.py`) so notebook experiments and FastAPI production inference execute the exact same transformations. Features were promoted across five incremental `GroupKFold` ablation stages (`Stage A → Stage E`), retaining only signal-positive transformations:

| Feature Domain | Count | Engineered Signals & Domain Rationale |
| :--- | :---: | :--- |
| **Size & Capacity** | 15 | `accommodates`, `bedrooms`, `beds`, parsed `bathrooms_parsed`, density ratios (`guests_per_bedroom`, `beds_per_guest`), and top interaction `entire_home_x_accommodates` |
| **Spatial & Landmarks** | 14 | Haversine distances to `LONDON_LANDMARKS` (West End/Soho, City of London, Canary Wharf, Heathrow, transit anchors), radial centrality & coordinate projections |
| **Room & Property** | 22 | `is_entire_home`, `is_shared_bath`, private/shared/hotel room indicators, and grouped property taxonomy encodings |
| **Amenities & Luxury** | 16 | Regex-extracted `AMENITY_PATTERNS` flags (Air Conditioning, Dishwasher, Gym, Elevator, Balcony, Dedicated Workspace, Parking), total `amenity_count` & composite `luxury_amenity_score` |
| **MPS Crime & ONS** | 12 | Borough crime totals, per-capita normalized crime rates, ONS 2025 population context & auto-enriched lookup features (`models/borough_context_lookup.json`) |
| **Booking & Host** | 4 | `minimum_nights`, `maximum_nights`, stay-flexibility ratios & log-transformed night bounds |
| **Borough One-Hot** | 32 | Explicit indicator matrix covering all 32 official London boroughs |
| **Total (`Stage E`)** | **115** | Locked production feature contract validated via `models/model_card_metadata.json` |

<p align="center">
  <img src="images/06_feature_ablation_5stage_cv.png" alt="5-Stage Feature Ablation on GroupKFold CV" width="95%" />
</p>

---

## 🤖 4. Modeling Methodology, Log-Space Calibration & 3-Engine Simplex Ensemble

### 4.1 Log-Space Target Optimization & Post-`expm1` Jensen Calibration

Nightly London rental rates span more than two orders of magnitude with severe right-tail skewness. Optimizing raw GBP squared error forces tree splits to chase extreme luxury outliers at the expense of mass-market accuracy.

All candidate models train on the variance-stabilized log target $z = \ln(1 + y)$ and invert back to GBP via:

$$
\hat{y}_{\text{median}}(x) = \exp\!\big(\hat{z}(x)\big) - 1
$$

Under approximately symmetric log-space residuals, $\hat{y}_{\text{median}}$ estimates the conditional **median** nightly rate — ideal for competitive listing velocity and minimizing RMSLE/MAE. However, by **Jensen's inequality**, $\mathbb{E}[\exp(Z)] \ge \exp(\mathbb{E}[Z])$, meaning raw back-transformation systematically underestimates expected mean revenue. We therefore fit a single post-`expm1` multiplicative calibration scalar **$\alpha = 1.0723$** strictly on OOF CV predictions to expose a dual **Calibrated Mean** estimator alongside the primary Median:

$$
\hat{y}_{\text{mean}}(x) = \alpha \cdot \hat{y}_{\text{median}}(x), \qquad \alpha = 1.0723
$$

### 4.2 11-Family Tournament & Orthogonal 3-Engine Simplex Blending

After benchmarking 11 diverse modeling families (Dummy baseline, Ridge/ElasticNet, Random Forest, ExtraTrees, HistGradientBoosting, and tuned GBDT libraries) under identical 5-Fold host-grouped splits, the top three gradient boosting engines — chosen specifically for their **architectural orthogonality** — were blended via constrained simplex optimization on OOF log predictions:

$$
\hat{z}_{\text{ens}}(x) = 0.44\,\hat{z}_{\text{XGB}}(x) + 0.36\,\hat{z}_{\text{CAT}}(x) + 0.20\,\hat{z}_{\text{LGB}}(x)
$$

- **XGBoost (`44%` — `Lossguide63`):** Histogram leaf-wise tree growth with strong L2 leaf regularization.
- **CatBoost (`36%` — `DeepDepth8`):** Oblivious (symmetric) decision trees that act as structural regularizers against high-order feature interaction noise.
- **LightGBM (`20%` — `SlowReg63`):** Low-learning-rate regularized leaf-wise boosting contributing complementary split boundaries.

### 4.3 One-Time Sealed Holdout Verification (`n = 11,757` Unseen Hosts)

Every architecture generalized better on the unsealed holdout Test set than on 5-Fold CV, confirming zero leakage and zero hyperparameter overfitting:

| Rank | Model Architecture | Family | 5-Fold CV RMSE | Sealed Test RMSE | CV → Test Gap | Production Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Ensemble: Weighted GBDT (Log)** | **Ensemble** | **£116.62** | **£108.15** | **-£8.47** | **CHAMPION (`-38.3%` vs Dummy)** |
| #2 | LightGBM (`SlowReg63 Tuned`) | Boosting (Tuned) | £116.90 | £108.33 | -£8.57 | Simplex Member (`20%`) |
| #3 | XGBoost (`Lossguide63 Tuned`) | Boosting (Tuned) | £116.80 | £108.45 | -£8.35 | Simplex Member (`44%`) |
| #4 | Ensemble + Mean Calib (`α=1.0723`) | Ensemble (Calib) | £115.34 | £108.45 | -£6.89 | Expected Revenue (`R² = 0.6038`) |
| #5 | CatBoost (`DeepDepth8 Tuned`) | Boosting (Tuned) | £117.06 | £108.58 | -£8.48 | Simplex Member (`36%`) |
| #6 | Ridge (`L2, alpha=10`) | Linear | £123.34 | £113.72 | -£9.62 | Linear Benchmark |
| #7 | Dummy (Median Baseline) | Baseline | £193.61 | £175.77 | -£17.84 | Floor Baseline |

**Champion Sealed Test Error Profile:**
- **RMSE:** `£108.15` | **MAE:** `£57.09` | **Median Abs Error (`P50`):** `£30.40`
- **RMSLE:** `0.3626` | **$R^2$:** `0.6059`
- **Relative Accuracy Corridors:** **`58.5%`** within `±25%` · **`72.6%`** within `±35%` · **`86.3%`** within `±50%`

<p align="center">
  <img src="images/11_test_set_unsealing_and_generalization.png" alt="Sealed Test Unsealing and Generalization" width="95%" />
</p>

---

## 🛡️ 5. Distribution-Free Multiplicative Conformal Uncertainty

Fixed additive error intervals ($\hat{y} \pm q$) break down immediately on real estate pricing: a flat `±£120` band produces nonsensical negative lower bounds for a `£65` Croydon private room while severely under-covering a `£600` Kensington luxury flat.

Instead, we calibrate **distribution-free multiplicative conformal intervals** in log-space. From host-disjoint OOF absolute log-residuals $r_i = \big|\ln(1 + y_i) - \hat{z}_i\big|$, we extract exact empirical quantiles **`q80 = 0.413`** and **`q90 = 0.557`**. For any incoming property $x$, the strictly positive, scale-adaptive conformal band is computed deterministically as:

$$
\text{PI}_{1-\alpha}(x) = \Big[\max\!\big(0,\;\exp(\hat{z}(x) - q_{1-\alpha}) - 1\big),\;\; \exp(\hat{z}(x) + q_{1-\alpha}) - 1\Big]
$$

### Verified Coverage Across Price Tiers (Sealed Test Audit)

| Price Tier | Sealed Test `n` | 80% PI Coverage (Target 80%) | 90% PI Coverage (Target 90%) | Calibration Drift (90%) |
| :--- | :---: | :---: | :---: | :---: |
| **Budget (`≤ £100`)** | 3,128 | 80.72% | 90.35% | `+0.35 pp` |
| **Mid-Range (`£100 – £175`)** | 2,975 | 78.89% | 88.74% | `-1.26 pp` |
| **Upper-Mid (`£175 – £300`)** | 3,639 | 83.35% | 92.22% | `+2.22 pp` |
| **Luxury (`> £300`)** | 2,015 | 80.05% | 90.72% | `+0.72 pp` |
| **Overall Sealed Test** | **11,757** | **80.96%** | **90.58%** | **`+0.58 pp`** |

<p align="center">
  <img src="images/10_conformal_prediction_intervals.png" alt="Multiplicative Conformal Prediction Intervals" width="95%" />
</p>

---

## 🧠 6. Global Explainability, Counterfactual Simulation & Spatial Fairness Audit

### 6.1 Out-of-Sample Permutation Importance & Cross-Architecture Consensus

Because native split gain can bias toward high-cardinality continuous features, we audit true feature signal via **out-of-sample permutation degradation** ($\Delta\text{RMSLE}$ and $\Delta\text{RMSE}$) directly on the `11,757` unseen-host Test listings:

| Feature Domain | Features | Native Gain Share | Out-of-Sample ΔRMSLE | Out-of-Sample ΔRMSE (£) |
| :--- | :---: | :---: | :---: | :---: |
| **Size & Capacity** | 15 | 35.41% | **+0.2746** | **+£52.8** |
| **Spatial & Landmarks** | 14 | 11.05% | +0.0701 | +£17.7 |
| **Room & Property** | 22 | 34.67% | +0.0650 | +£7.4 |
| **Amenities & Luxury** | 16 | 8.71% | +0.0327 | +£5.7 |
| **MPS Crime & ONS** | 12 | 6.19% | +0.0154 | +£5.2 |
| **Booking & Host** | 4 | 2.46% | +0.0125 | +£1.9 |
| **Borough One-Hot** | 32 | 1.50% | +0.0001 | +£0.1 |

- **Top Engineered Signal:** The custom interaction **`entire_home_x_accommodates`** (`+0.0415 ΔRMSLE`) ranks **`#1` across all 115 features**, ahead of raw `accommodates` (`#2`, `+0.0306`), `bedrooms` (`#3`, `+0.0289`), `bathrooms_parsed` (`#4`, `+0.0199`), and `dist_west_end_soho_km` (`#5`, `+0.0128`).
- **Cross-Model Rank Stability:** Feature importance orderings remain highly consistent across distinct boosting families (**`LightGBM–CatBoost Spearman r = 0.957`**; `XGBoost–LightGBM r = 0.726`; `XGBoost–CatBoost r = 0.717`).

<p align="center">
  <img src="images/14_global_explainability_and_permutation_importance.png" alt="Global Explainability and Permutation Importance" width="95%" />
</p>

### 6.2 32-Borough Spatial Equity & Subgroup Safety Guardrails

- **Borough-Level Equity:** Across all 32 official London boroughs, **27 / 32** achieve 90% conformal coverage inside the strict `[85%–95%]` equity corridor (**median borough coverage `90.3%`**, **median borough RMSLE `0.3538`**).
- **Subgroup Audit & Responsible AI Guardrail:**

| Room Segment | Sealed Test `n` | Median Price | Sealed Test RMSE | Production Policy |
| :--- | :---: | :---: | :---: | :--- |
| **Entire home/apt** | 7,703 | £217.6 | £120.96 | Core production segment |
| **Private room** | 4,000 | £79.2 | £72.77 | Core production segment |
| **Shared room** | 39 | £48.5 | £49.65 | Low-volume niche segment |
| **Hotel room** | 15 | £249.0 | £486.22 | **Automatic `Model Advisory` warning banner in API & UI** |

<p align="center">
  <img src="images/13_geographic_and_subgroup_fairness.png" alt="Geographic and Subgroup Fairness across 32 Boroughs" width="95%" />
</p>

### 6.3 End-to-End Counterfactual Revenue Simulator (`POST /what-if`)

Rather than approximating host upgrades with static linear coefficients that ignore non-linear tree interactions, `RentPulseEngine.simulate_what_if()` mutates the raw listing configuration (adding Air Conditioning, adding a Luxury Amenity Bundle, expanding `+1 Bedroom & +2 Guests`, or relaxing `minimum_nights`) and re-executes the entire 115-feature Stage E pipeline through all three GBDT models. Nightly deltas are projected consistently across **Monthly (`× 20 booked nights`)** and **Annual (`× 240 booked nights`, ~66% occupancy)** ROI ledgers.

<p align="center">
  <img src="images/15_local_shapley_and_counterfactual_pricing.png" alt="Local Shapley and Counterfactual Pricing" width="95%" />
</p>

### 6.4 Live Production Forensics Interface Verification

All holdout metrics, 7-domain permutation importances, price-tier conformal calibrations, and model leaderboard rankings above are served directly from `GET /analytics` inside the live production **Analytics & Forensics** module:

<p align="center">
  <img src="app/static/assets/screenshots/04_analytics_forensics.png" alt="Live Production Analytics Forensics & Conformal Calibration" width="95%" />
</p>

<p align="center">
  <img src="app/static/assets/screenshots/05_analytics_leaderboard.png" alt="Live Production Top-10 Predictors & Sealed Holdout Leaderboard" width="95%" />
</p>

---

## 🧪 7. Automated Verification, Live OpenAPI Contract & Cloud Runtime Hardening

### 7.1 Automated Parity Test Suite (`tests/test_api.py`)

A persistent risk in ML deployment is **training-serving skew**, where slight preprocessing discrepancies or library version mismatches silently corrupt live API predictions. `tests/test_api.py` enforces automated regression protection through FastAPI's `TestClient` (**`3 passed` in `~4.3s`**):

| Test Function | Verified System & Statistical Guarantees |
| :--- | :--- |
| `test_health_and_boroughs` | Confirms `/health` service readiness (`115` Stage E features, `32` official London boroughs) and validates `/boroughs` coordinate payloads |
| `test_golden_vectors_exact_parity` | Replays **25 frozen sealed Test vectors** (`models/golden_test_vectors.json`) through live `POST /predict` and asserts **bit-for-bit equality (`£0.000000` max drift)** against offline notebook predictions |
| `test_predict_monotonicity_and_what_if` | Verifies economic sanity constraints (larger/higher-tier configurations and valid conformal ordering `PI90_lo ≤ PI80_lo ≤ Median ≤ PI80_hi ≤ PI90_hi`) plus end-to-end `POST /what-if` counterfactual execution |

### 7.2 Production Cloud Deployment & Linux Runtime Hardening (FastAPI Cloud)

Deploying a multi-engine GBDT stack (`XGBoost + CatBoost + LightGBM`) onto a managed, minimal Linux PaaS (`https://london-rentpulse-ml.fastapicloud.dev`) exposed four concrete MLOps runtime boundaries that were systematically diagnosed from container build/runtime logs and resolved cleanly in source control:

| Cloud Deployment Boundary | Root Cause Observed in Container Logs | Production Engineering Fix |
| :--- | :--- | :--- |
| **Python Interpreter Drift** | `uv` builder defaulted to `CPython 3.15.2`, where `catboost==1.2.10` lacked prebuilt Linux wheels and triggered a failing `CMake`/`Ninja` source build | Added `.python-version` (`3.13`) in repository root to pin `CPython 3.13` matching the exact serialization environment |
| **Managed CLI Entrypoint** | FastAPI Cloud executes `fastapi run` in production; base `fastapi` package omitted `fastapi-cli` (`RuntimeError: install fastapi[standard]`) | Upgraded `requirements.txt` to `fastapi[standard]==0.165.0` while keeping all ML package versions strictly pinned |
| **Package Auto-Discovery & `sys.path`** | Without package markers, `fastapi run` resolved `/app/app` as working root, causing `ModuleNotFoundError: No module named 'src'` | Added `app/__init__.py` and `src/__init__.py` alongside a deterministic `_ROOT_DIR` `sys.path` guard at the top of `app/api.py` |
| **Missing System OpenMP (`libgomp.so.1`)** | Minimal Linux container lacked system `libgomp1`, causing `OSError: libgomp.so.1` when unpickling `LightGBM` inside `RentPulseEngine()` | Configured `LD_LIBRARY_PATH=/tmp` and implemented `_ensure_libgomp()` in `app/api.py` to symlink the `libgomp` shared object bundled inside `scikit-learn` to `/tmp/libgomp.so.1` prior to model import |

### 7.3 Live OpenAPI 3.1 Contract & Key Production Patterns

The deployed API automatically exposes validated Pydantic v2 schemas and interactive try-it-out endpoints at **[`https://london-rentpulse-ml.fastapicloud.dev/docs`](https://london-rentpulse-ml.fastapicloud.dev/docs)**:

<p align="center">
  <img src="app/static/assets/screenshots/07_api_swagger_docs.png" alt="Live Production FastAPI OpenAPI 3.1 Swagger UI" width="95%" />
</p>

- **Deterministic Precomputed Analytics (`src/build_dashboard_data.py`):** Offline-scores all 32 boroughs across 3 standardized benchmarks (`Private Room`, `1-Bed Flat`, `3-Bed Luxury`) and simplifies GeoJSON polygon geometries into a single `392.8 KB` `models/dashboard_analytics.json` file for instantaneous `60 fps` map rendering.
- **Exact Dependency Pinning (`requirements.txt`):** All 12 runtime packages (`fastapi[standard]==0.165.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `pandas==3.1.2`, `numpy==2.5.5`, `joblib==1.6.0`) are version-locked to the exact serialization environment of `london_rentpulse_champion.joblib`.
- **Zero-Build Static SPA (`app/static/`):** Authoring vanilla HTML5/CSS3/JS with Leaflet Dark OSM and Apache ECharts eliminates Node.js build chains while keeping container image layers compact and deployment instantaneous.

---

## ⚠️ 8. Trade-offs, Limitations & Container Portability

> [!IMPORTANT]
> **Dual-Target Production Portability (FastAPI Cloud + Docker):** Alongside the live **FastAPI Cloud** deployment (`https://london-rentpulse-ml.fastapicloud.dev`), the repository ships a portable production `Dockerfile` targeting **`python:3.13-slim`** on port **`7860`** with explicit `libgomp1` installation for self-hosted Linux servers or Hugging Face Spaces. Because the 3-engine ensemble artifact (`models/london_rentpulse_champion.joblib`) is loaded into memory once at FastAPI startup, cold-start initialization completes in ~2–3 seconds while live cloud `/predict` responses return in **`~240 ms` end-to-end** (sub-`50 ms` server compute).

Additional engineering trade-offs and future roadmap items documented transparently:

1. **Cross-Sectional Snapshot vs. Calendar Seasonality:** Inside Airbnb captures cross-sectional nightly rates rather than dynamic 365-day seasonal yield curves (summer peaks, Wimbledon, New Year's Eve). Ingesting forward calendar availability series would enable date-conditioned dynamic pricing.
2. **Multimodal Unobserved Signals:** Structured capacity, coordinates, and regex-parsed amenities capture the dominant variance, yet interior design aesthetics, listing photography quality, and review sentiment remain unobserved. Fusing vision/NLP embeddings is a clear next iteration.
3. **Dedicated Boutique Hotel Modeling (`Hotel room` Segment):** With only `n = 15` holdout instances and high pricing dispersion (`RMSE £486.22`), boutique hotel inventory behaves structurally differently from residential short-term rentals. The current system transparently flags every `Hotel room` query with an automatic **`Model Advisory`** banner; a commercial rollout should isolate hotel inventory into a dedicated model or upstream filter.
4. **Observational vs. Causal Uplifts (`POST /what-if`):** Counterfactual upgrade simulations reflect conditional associations learned across `58,971` observational listings rather than randomized host experiments and should be paired with real capital expenditure estimates before renovation decisions.

---

<div align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="52" />
  <p>Technical Documentation by <strong><a href="https://github.com/MikaelRadan">Mikael Radan</a></strong></p>
</div>