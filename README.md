<p align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="90" />
</p>

# 🏙️ London RentPulse ML — Geospatial Rental Pricing & Conformal Intelligence

**End-to-end production machine learning system and bespoke FastAPI geospatial studio unifying 58,971 London Airbnb listings, Metropolitan Police (MPS) 12-month crime records, and ONS 2025 borough demographics under a strictly zero-leakage 3-Engine GBDT ensemble and distribution-free conformal uncertainty engine.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-FastAPI%20Cloud-10B981?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-009688?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev/docs)
[![GBDT](https://img.shields.io/badge/Ensemble-XGB%20%2B%20CAT%20%2B%20LGB-9B0E27?style=flat)](#sealed-holdout-model-leaderboard)
[![Conformal](https://img.shields.io/badge/Conformal%20PI-90.6%25%20Verified-2E739B?style=flat)](#conformal-uncertainty--32-borough-fairness)
[![ECharts](https://img.shields.io/badge/Leaflet%20%2B%20ECharts-Interactive-D49B35?style=flat)](#bespoke-5-module-web-studio)
[![Pytest](https://img.shields.io/badge/Pytest-3%2F3%20Exact%20Parity-10B981?style=flat&logo=pytest&logoColor=white)](tests/test_api.py)
[![Docker](https://img.shields.io/badge/Docker-Port%207860-2496ED?style=flat&logo=docker&logoColor=white)](Dockerfile)

🚀 **Live Web Dashboard:** [https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)

📘 **Interactive API Docs:** [Swagger UI Documentation (`/docs`)](https://london-rentpulse-ml.fastapicloud.dev/docs)

📄 **Deep-Dive Documentation:** [Engineering & ML Technical Report (`TECHNICAL_REPORT.md`)](TECHNICAL_REPORT.md)

<p align="center">
  <a href="[https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)" target="_blank">
    <img src="app/static/assets/screenshots/01_live_map.png" alt="London RentPulse ML — Live 32-Borough Geospatial Map" width="100%" />
  </a>
</p>

---

## 📌 Executive Highlights

| Architectural Dimension | Implemented Engineering Capability |
| :--- | :--- |
| **Multi-Source Geospatial Fusion** | Deterministically joins **58,971 Inside Airbnb listings** across all **32 official London boroughs** with **MPS 12-month recorded crime** and **ONS 2025 population** statistics (`src/data_merger.py`) |
| **Zero-Leakage Host Partitioning** | Strict **`GroupKFold` by `host_id`** (`0` host overlap) with fold-isolated winsorization (`FoldQuantileClipper`) and a one-time unsealed holdout audit (**`n = 11,757`** listings across **`5,761`** unseen hosts) |
| **Stage E Feature Pipeline (115 Cols)** | Centralized `LondonFeatureEngineer` (`src/features.py`) computing landmark haversine distances, structural ratios, luxury amenity regex signals, and the #1 interaction `entire_home_x_accommodates` |
| **3-Engine Simplex GBDT Ensemble** | Log-space weighted blend (**`44% XGBoost + 36% CatBoost + 20% LightGBM`**) achieving **`£108.15` Sealed Test RMSE** (`-38.3%` vs. Dummy baseline, beating its own `£116.62` 5-Fold CV) plus Jensen mean calibration (`α = 1.0723`) |
| **Distribution-Free Conformal Bands** | Scale-adaptive multiplicative log-space intervals (`q80 = 0.413`, `q90 = 0.557`) hitting **`80.96%`** and **`90.58%`** verified Test coverage across Budget to Luxury tiers and **`27/32`** boroughs inside `[85%–95%]` |
| **Bespoke 5-Tab Dark Studio** | Zero-build FastAPI + Leaflet Dark OSM GeoJSON + Apache ECharts SPA featuring **Live Map**, **Price Studio**, **What-If Lab**, **Analytics & Forensics**, and an interactive **Field Manual Guide** |
| **Live Cloud Deployment & Parity** | Deployed live on **FastAPI Cloud** (Python `3.13` + Linux OpenMP runtime) with automated **`pytest`** CI (**`3/3 passed`**) verifying **bit-for-bit parity (`£0.000000` max drift across 25 golden Test vectors)** and SHA-256 locks |

---

## ⚙️ System Architecture & End-to-End Data Flow

```text
                Web Browser (5-Tab SPA)  •  Swagger UI (/docs)  •  API Clients
                                              │
                                              ▼
                       ┌──────────────────────────────────────────────┐
                       │         FastAPI Production Runtime           │
                       │    (app/api.py + Pydantic v2 Validation)     │
                       └───────┬──────────────────────┬───────────────┘
                               │                      │
              ┌────────────────┘                      └────────────────┐
              ▼                                                        ▼
┌───────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│   Real-Time Inference & Counterfactuals   │    │    Precomputed Geospatial Analytics      │
│   POST /predict   •   POST /what-if       │    │    GET /analytics  •  GET /boroughs      │
│                                           │    │                                          │
│   1. Auto ONS/MPS Borough Enrichment      │    │   models/dashboard_analytics.json        │
│      (models/borough_context_lookup.json) │    │   • 32-Borough 3-Tier Price Benchmarks   │
│   2. Stage E Pipeline (115 Features)      │    │   • Simplified 60fps London GeoJSON      │
│      LondonFeatureEngineer + Clipping     │    │   • Sealed Test Leaderboard & Fairness   │
│   3. 3-Engine GBDT Log-Space Simplex      │    │   • 7-Domain Permutation Explainability  │
│      44% XGB  +  36% CAT  +  20% LGB      │    └──────────────────────────────────────────┘
│   4. Jensen Mean (α=1.0723) + Conformal   │
│      PI80 / PI90 + Hotel Room Guardrail   │
└───────────────────────────────────────────┘
```

---

## 🖥️ Bespoke 5-Module Web Studio

Served directly by FastAPI with zero Node.js build overhead, the custom Obsidian-Crimson web application synchronizes geospatial exploration, live pricing inference, counterfactual simulation, and model forensics in one unified workspace:

| Workspace | Core Interactive Capabilities |
| :--- | :--- |
| **🗺️ Live Map** | Watermark-free Dark OSM choropleth with real 32-borough GeoJSON boundaries, direct 32-borough jump selector, live **Borough Inspector**, and 4 color-distinct layers (**1-Bed Price**, **Luxury 3-Bed**, **MPS Crime 12m**, **Inventory**) |
| **🎛️ Price Studio** | Real-time `POST /predict` inference with automatic ONS/MPS enrichment, Recommended Median vs. Calibrated Mean (`α = 1.0723`), zero-overlap 80%/90% conformal bands, 3-Engine concentric consensus ring, and live pricing strategy insights |
| **🚀 What-If Lab** | End-to-end counterfactual revenue simulator (`POST /what-if`) recalculating all 115 Stage E interactions to quantify nightly, monthly (`+20 nights`), and annual (`+240 nights`) ROI for actionable host upgrades |
| **⚔️ Analytics & Forensics** | Executive sparkline KPIs, 7-Domain out-of-sample permutation importance, price-tier conformal calibration chart, domain-synced Top-10 predictors, Sealed Test Leaderboard, and a searchable/sortable 32-borough audit ledger |
| **📘 Guide** | Built-in Platform Field Manual with quick-jump module controls, 15-second operational workflows, exact statistical glossary, and transparent model safety boundaries |

### 📸 Live Platform & API Visual Tour

| 🎛️ Price Studio (Real-Time 3-Engine Inference) | 🚀 What-If Lab (Counterfactual ROI Simulator) |
| :---: | :---: |
| ![Price Studio](app/static/assets/screenshots/02_price_studio.png) | ![What-If Lab](app/static/assets/screenshots/03_what_if_lab.png) |
| **⚔️ Analytics — Forensics & Conformal Calibration** | **🏆 Analytics — Top-10 Predictors & Holdout Leaderboard** |
| ![Analytics Forensics](app/static/assets/screenshots/04_analytics_forensics.png) | ![Analytics Leaderboard](app/static/assets/screenshots/05_analytics_leaderboard.png) |
| **📘 Platform Field Manual & Safety Guardrails** | **⚡ Live OpenAPI 3.1 / Swagger UI (`/docs`)** |
| ![Platform Guide](app/static/assets/screenshots/06_platform_guide.png) | ![Swagger API Docs](app/static/assets/screenshots/07_api_swagger_docs.png) |

---

## 🏆 Sealed Holdout Model Leaderboard

All candidate architectures were tuned and locked strictly on **5-Fold Host-Grouped Cross-Validation (`GroupKFold`)** before touching the sealed holdout set (`n = 11,757` listings, `5,761` unseen hosts):

| Rank | Model Architecture | Family | 5-Fold CV RMSE | Sealed Test RMSE | CV → Test Gap | Production Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Ensemble: Weighted GBDT (Log)** | **Ensemble** | **£116.62** | **£108.15** | **-£8.47** | **CHAMPION** |
| #2 | LightGBM (`SlowReg63 Tuned`) | Boosting (Tuned) | £116.90 | £108.33 | -£8.57 | Simplex Member (`20%`) |
| #3 | XGBoost (`Lossguide63 Tuned`) | Boosting (Tuned) | £116.80 | £108.45 | -£8.35 | Simplex Member (`44%`) |
| #4 | Ensemble: Weighted + Mean Calib (`α=1.0723`) | Ensemble (Calib) | £115.34 | £108.45 | -£6.89 | Expected Revenue Est. |
| #5 | CatBoost (`DeepDepth8 Tuned`) | Boosting (Tuned) | £117.06 | £108.58 | -£8.48 | Simplex Member (`36%`) |
| #6 | Ridge (`L2, alpha=10`) | Linear | £123.34 | £113.72 | -£9.62 | Linear Benchmark |
| #7 | Dummy (Median Baseline) | Baseline | £193.61 | £175.77 | -£17.84 | Floor Baseline |

**Additional Champion Sealed Test Metrics:** `MAE £57.09` · `Median Abs Error (P50) £30.40` · `RMSLE 0.3626` · `R² 0.6059` · `58.5% within ±25%` · `86.3% within ±50%`.

---

## 🛡️ Conformal Uncertainty & 32-Borough Fairness

Rather than symmetric additive intervals that break on skewed housing prices, residuals are calibrated in log-space (`q80 = 0.413`, `q90 = 0.557`) so uncertainty scales multiplicatively across every price bracket:

| Price Tier | Sealed Test `n` | 80% PI Coverage (Target 80%) | 90% PI Coverage (Target 90%) | Calibration Drift (90%) |
| :--- | :---: | :---: | :---: | :---: |
| **Budget (`≤ £100`)** | 3,128 | 80.72% | 90.35% | `+0.35 pp` |
| **Mid-Range (`£100 – £175`)** | 2,975 | 78.89% | 88.74% | `-1.26 pp` |
| **Upper-Mid (`£175 – £300`)** | 3,639 | 83.35% | 92.22% | `+2.22 pp` |
| **Luxury (`> £300`)** | 2,015 | 80.05% | 90.72% | `+0.72 pp` |
| **Overall Sealed Test** | **11,757** | **80.96%** | **90.58%** | **`+0.58 pp`** |

- **Spatial Equity Across London:** **27 of 32 boroughs** fall inside the strict `[85%–95%]` 90% coverage corridor (median borough coverage **`90.3%`**, median borough RMSLE **`0.3538`**).
- **Global Explainability Signal:** Out-of-sample permutation testing on all `11,757` unseen-host listings ranks `Size & Capacity` (`+0.2746 ΔRMSLE`, `+£52.8`) and `Spatial & Landmarks` (`+0.0701 ΔRMSLE`, `+£17.7`) highest, with the engineered interaction `entire_home_x_accommodates` (`+0.0415 ΔRMSLE`) ranking **#1 across all 115 features** (`LightGBM–CatBoost Spearman r = 0.957`).

---

## 📊 Research & Forensics Visual Gallery

### 1. Sealed Test Unsealing & Generalization Audit
Confirms zero overfitting between 5-Fold GroupKFold CV and the unseen-host holdout set across every evaluated model family.

<p align="center">
  <img src="images/11_test_set_unsealing_and_generalization.png" alt="Sealed Test Unsealing and Generalization" width="95%" />
</p>

### 2. London Geospatial Price & Crime Dynamics
Illustrates central London price gradients alongside 12-month MPS recorded crime distribution across all 32 boroughs.

<p align="center">
  <img src="images/03_london_geospatial_price_and_crime_maps.png" alt="London Geospatial Price and Crime Maps" width="95%" />
</p>

### 3. Global Explainability & Out-of-Sample Permutation Importance
Quantifies true out-of-sample degradation (`ΔRMSLE` and `ΔRMSE £`) across all 7 engineered feature domains and top individual predictors.

<p align="center">
  <img src="images/14_global_explainability_and_permutation_importance.png" alt="Global Explainability and Permutation Importance" width="95%" />
</p>

### 4. Geographic & Subgroup Fairness Across 32 Boroughs
Audits per-borough conformal coverage, RMSLE equity, and room-type error profiles (identifying the high-variance `Hotel room` guardrail).

<p align="center">
  <img src="images/13_geographic_and_subgroup_fairness.png" alt="Geographic and Subgroup Fairness" width="95%" />
</p>

<details>
<summary><strong>📂 Expand all 11 additional EDA, Ablation, Tournament, Conformal & Local Shapley charts</strong></summary>

<br />

| Analysis Stage | Visualization |
| :--- | :--- |
| **Target Distribution & Room Types** | ![Target Distribution](images/01_target_distribution_and_room_types.png) |
| **Crime–Price Paradox (32 Boroughs)** | ![Crime Price Paradox](images/02_crime_price_paradox_32_boroughs.png) |
| **Property Structure & Amenities EDA** | ![Property Structure EDA](images/04_property_structure_and_amenities_eda.png) |
| **Host Concentration & Feature Correlations** | ![Host Concentration](images/05_host_concentration_and_feature_correlations.png) |
| **5-Stage Feature Ablation (GroupKFold CV)** | ![5-Stage Ablation](images/06_feature_ablation_5stage_cv.png) |
| **Target Transformation & Feature Signal** | ![Target Transform](images/07_target_transform_and_feature_signal.png) |
| **11-Family Model Tournament** | ![Model Tournament](images/08_model_tournament_11_families.png) |
| **Ensemble Blending & Mean Calibration** | ![Ensemble Blending](images/09_ensemble_blending_and_calibration.png) |
| **Multiplicative Conformal Prediction Intervals** | ![Conformal Intervals](images/10_conformal_prediction_intervals.png) |
| **Sealed Test Residual Forensics** | ![Residual Forensics](images/12_test_residual_forensics.png) |
| **Local Shapley & Counterfactual Pricing** | ![Local Shapley](images/15_local_shapley_and_counterfactual_pricing.png) |

</details>

---

## 🔌 Core API Endpoints

Full interactive schemas and live try-it-out controls are exposed at **[`/docs`](https://london-rentpulse-ml.fastapicloud.dev/docs)** (Swagger UI) and **[`/redoc`](https://london-rentpulse-ml.fastapicloud.dev/redoc)**:

| Domain | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **Web UI & Health** | `GET /`, `GET /health` | Serves the 5-tab interactive studio and verifies service readiness (`115` features, `32` boroughs) |
| **Geospatial Metadata** | `GET /boroughs`, `GET /analytics` | Returns official 32-borough coordinates, precomputed 3-tier benchmarks, leaderboard, and simplified GeoJSON |
| **Model Governance** | `GET /model-info` | Exposes locked model card metadata, simplex weights, conformal quantiles, and SHA-256 verification state |
| **Live Pricing** | `POST /predict` | Executes real-time 3-engine GBDT inference with ONS/MPS auto-enrichment, 80%/90% conformal bands, and safety advisory |
| **Revenue Simulator** | `POST /what-if` | Runs end-to-end ceteris-paribus counterfactual upgrades (AC, Luxury Bundle, capacity expansion) across all 115 features |

---

## 🔬 Honest Methodological Limitations

- **Cross-Sectional Snapshot vs. Dynamic Seasonality:** Inside Airbnb captures cross-sectional listed nightly rates rather than 365-day calendar elasticity (summer peaks, Wimbledon, or holiday demand surges). Predictions represent baseline market positioning rather than date-specific yield management.
- **High-Variance `Hotel room` Tail (`n = 15` in Test):** Entire homes and Private rooms account for `>99%` of London inventory and calibrate tightly (`RMSE £72.77–£120.96`). Boutique `Hotel room` listings exhibit extreme price dispersion (`RMSE £486.22`); rather than hiding this failure mode, both the API and Price Studio trigger an explicit **`Model Advisory`** guardrail whenever `Hotel room` is selected.
- **Unobserved Interior Aesthetics & Host Reputation Text:** Structured amenities and capacity explain the bulk of variance, yet interior design photography, natural lighting, and free-text review sentiment remain unobserved. Multimodal image/text embeddings are a natural next phase.
- **Observational Counterfactuals (`POST /what-if`):** Simulated amenity and capacity uplifts reflect conditional market associations learned across `58,971` listings rather than randomized controlled trials; upgrade ROI should be read as directional market guidance alongside local renovation costs.

---

## 🗂️ Repository Structure

```text
London-RentPulse-ML/
├── app/
│   ├── __init__.py                        # Python package marker for FastAPI Cloud auto-discovery
│   ├── api.py                             # FastAPI entry point, Linux OpenMP bootstrap & SPA mount
│   └── static/
│       ├── index.html                     # 5-tab dark Obsidian-Crimson web application
│       ├── styles.css                     # Glassmorphism, cursor spotlight & ROG palette styling
│       ├── app.js                         # Leaflet dark OSM GeoJSON map & Apache ECharts engine
│       └── assets/
│           ├── MR_logo_clean.png          # High-resolution MR brand crest
│           └── screenshots/               # 7 production UI & Swagger API screenshots
├── models/
│   ├── london_rentpulse_champion.joblib   # Serialized 3-engine GBDT ensemble + Stage E pipeline
│   ├── borough_context_lookup.json        # Official ONS 2025 & MPS 12m crime lookup (32 boroughs)
│   ├── dashboard_analytics.json           # Precomputed 32-borough benchmarks & simplified GeoJSON
│   ├── golden_test_vectors.json           # 25 frozen Test vectors for bit-for-bit parity CI
│   └── model_card_metadata.json           # Locked CV/Test metrics, calibration scalars & SHA-256
├── notebooks/
│   └── london_price_crime_ml.ipynb        # End-to-end 5-phase research, ablation & unsealing audit
├── src/
│   ├── __init__.py                        # Core ML package marker
│   ├── features.py                        # LondonFeatureEngineer, FoldQuantileClipper & landmarks
│   ├── inference.py                       # Production RentPulseEngine & What-If simulator
│   ├── build_dashboard_data.py            # Deterministic analytics & GeoJSON builder
│   └── data_merger.py                     # Multi-source Airbnb + MPS + ONS ingestion pipeline
├── tests/
│   └── test_api.py                        # Automated pytest suite (API + exact golden parity)
├── images/                                # 15 publication-grade EDA, CV & forensics figures
├── .python-version                        # Pins Python 3.13 for FastAPI Cloud uv builder
├── .dockerignore                          # Slim Docker build context rules
├── .gitignore                             # Excludes .venv/, heavy raw data/, caches & OS junk
├── Dockerfile                             # Production Python 3.13-slim container (port 7860)
├── requirements.txt                       # Exact version-pinned dependencies (fastapi[standard])
├── README.md                              # Project overview, live links & visual tour (this file)
└── TECHNICAL_REPORT.md                    # Deep-dive engineering & ML methodology report
```

---

## ⚡ Quickstart & Deployment

### 1. Local Setup (Python 3.13)
```bash
git clone https://github.com/MikaelRadan/London-RentPulse-ML.git
cd London-RentPulse-ML

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn app.api:app --reload
```
Open **`[http://127.0.0.1:8000/](http://127.0.0.1:8000/)`** for the interactive web dashboard or **`[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`** for Swagger API documentation.

### 2. Cloud Production Deployment (FastAPI Cloud)
Deployed directly from GitHub (`main` branch) to **[https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)**:
* `.python-version` pins **Python `3.13`** for prebuilt Linux wheels (`catboost`, `xgboost`, `lightgbm`).
* `requirements.txt` includes `fastapi[standard]` for native production CLI execution (`app.api:app`).
* `LD_LIBRARY_PATH=/tmp` paired with the startup OpenMP bootstrap in `app/api.py` symlinks the bundled `libgomp.so.1` so `LightGBM` runs cleanly inside minimal Linux containers.

### 3. Docker Deployment (Port `7860`)
```bash
docker build -t london-rentpulse-ml .
docker run -p 7860:7860 london-rentpulse-ml
```
Open **`[http://127.0.0.1:7860/](http://127.0.0.1:7860/)`**.

### 4. Automated Verification (`pytest`)
```bash
python -m pytest -v
```
Runs **`tests/test_api.py`** (`3/3 passed`) validating `/health`, all 32 boroughs, **exact bit-for-bit parity (`£0.000000` max drift)** across 25 sealed golden vectors, monotonicity guarantees, and `/what-if` counterfactuals.

---

<div align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="52" />
  <p>Engineered by <strong><a href="[https://github.com/MikaelRadan](https://github.com/MikaelRadan)">Mikael Radan</a></strong></p>
  <p><em>Data Sources: Inside Airbnb (London) · Metropolitan Police Service (MPS) · Office for National Statistics (ONS UK)</em></p>
</div>