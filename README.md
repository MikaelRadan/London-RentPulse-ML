<p align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="90" />
</p>

# 🏙️ London RentPulse ML — Geospatial Rental Pricing & Conformal Intelligence

**End-to-end deployed machine learning application and FastAPI geospatial dashboard unifying 58,971 London Airbnb listings, Metropolitan Police (MPS) 12-month crime records, and ONS 2025 borough demographics using host-disjoint validation, a 3-engine GBDT ensemble, and multiplicative conformal prediction intervals.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-FastAPI%20Cloud-10B981?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev)
[![Pytest CI](https://github.com/MikaelRadan/London-RentPulse-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/MikaelRadan/London-RentPulse-ML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-009688?style=flat&logo=fastapi&logoColor=white)](https://london-rentpulse-ml.fastapicloud.dev/docs)
[![GBDT](https://img.shields.io/badge/Ensemble-XGB%20%2B%20CAT%20%2B%20LGB-9B0E27?style=flat)](#key-results--holdout-summary)
[![Docker](https://img.shields.io/badge/Docker-Port%207860-2496ED?style=flat&logo=docker&logoColor=white)](Dockerfile)

🚀 **Live Web Dashboard:** [https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev)

📘 **Interactive API Docs:** [Swagger UI Documentation (/docs)](https://london-rentpulse-ml.fastapicloud.dev/docs)

📄 **Technical Deep-Dive:** [Engineering & ML Methodology Report (TECHNICAL_REPORT.md)](TECHNICAL_REPORT.md)

<p align="center">
  <a href="https://london-rentpulse-ml.fastapicloud.dev" target="_blank">
    <img src="app/static/assets/screenshots/01_live_map.png" alt="London RentPulse ML — Live 32-Borough Geospatial Map" width="100%" />
  </a>
</p>

---

## 📌 Problem & Key Results

Short-term rental pricing in Greater London exhibits heavy right-tail skewness, sharp micro-geographic gradients confounded by central tourism density, and multi-listing host concentration where naive random splits leak host pricing formulas across folds.

**London RentPulse ML** addresses these challenges with **host-disjoint `GroupKFold` validation (`host_id`)**, a 115-feature Stage E pipeline (`src/features.py`), a log-space 3-engine GBDT simplex blend (**44% XGBoost + 36% CatBoost + 20% LightGBM**), and distribution-free multiplicative conformal intervals served via FastAPI.

### Key Results & Holdout Summary

Evaluated once on a held-out test set of **`11,757` listings across `5,761` unseen hosts** (`0` host overlap):

| Benchmark Metric | Sealed Holdout Result | Context & Statistical Note |
| :--- | :--- | :--- |
| **Champion Holdout RMSE** | **£108.15** (`MAE £57.09`, `P50 £30.40`, `RMSLE 0.3626`, `R² 0.6059`) | Consistent relative reduction vs. **Ridge (`£113.72`)** and **Dummy baseline (`£175.77`)**; lower absolute Test RMSE across all models (including Dummy, CV `£193.61` → Test `£175.77`) reflects a lighter right tail in the holdout split rather than proof of zero leakage |
| **Jensen Mean Calibration** | **$\alpha = 1.0723$** (post-`expm1` scalar) | Fitted on out-of-fold CV predictions; aligns closely with the log-normal theoretical expectation $\exp(\sigma^2 / 2) \approx 1.068$ at `RMSLE = 0.3626` |
| **Marginal Conformal Coverage** | **80.96%** (80% PI) · **90.58%** (90% PI) | Multiplicative log-space bands (`q80 = 0.413`, `q90 = 0.557`) span `[0.57×, 1.75×]` at 90% (e.g., `~£57–£175` around a `£100` median); **27/32 boroughs** fall inside `[85%–95%]` |
| **Serving Parity & CI** | **`£0.000000` max drift** across 25 golden Test vectors | Verified automatically on every push via [GitHub Actions CI](.github/workflows/ci.yml) (`pytest`, `3/3 passed`) |

*Full 7-model CV/Test leaderboard, 5-stage feature ablation, group permutation explainability, and 32-borough fairness analysis are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).*

---

## ⚙️ System Architecture & Data Flow

```text
                Web Browser (5-Tab SPA)  •  Swagger UI (/docs)  •  API Clients
                                              │
                                              ▼
                       ┌──────────────────────────────────────────────┐
                       │         FastAPI Application Runtime          │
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
│   2. Stage E Pipeline (115 Features)      │    │   • Simplified London Borough GeoJSON    │
│      LondonFeatureEngineer + Clipping     │    │   • Holdout Leaderboard & Borough Audit  │
│   3. 3-Engine GBDT Log-Space Simplex      │    │   • Domain Permutation Explainability    │
│      44% XGB  +  36% CAT  +  20% LGB      │    └──────────────────────────────────────────┘
│   4. Jensen Mean (α=1.0723) + Conformal   │
│      PI80 / PI90 + Hotel Room Guardrail   │
└───────────────────────────────────────────┘
```

---

## 🖥️ Interactive 5-Module Web App

Served directly by FastAPI with no separate frontend build step, the web interface connects **Leaflet** GeoJSON maps and **Apache ECharts** charts directly to live inference endpoints:

| Module | Interactive Capabilities |
| :--- | :--- |
| **🗺️ Live Map** | Dark OSM choropleth across all 32 London boroughs with borough jump selector, **Borough Inspector**, and 4 switchable layers (**1-Bed Price**, **Luxury 3-Bed**, **MPS Crime 12m**, **Inventory**) |
| **🎛️ Price Studio** | Real-time `POST /predict` inference with auto ONS/MPS enrichment, Median vs. Calibrated Mean (`α = 1.0723`), 80%/90% multiplicative conformal bands, 3-engine spread breakdown, and pricing insights |
| **🚀 What-If Lab** | End-to-end counterfactual simulator (`POST /what-if`) recalculating all 115 Stage E features to estimate nightly, monthly (`+20 nights`), and annual (`+240 nights`) revenue deltas for property upgrades |
| **⚔️ Analytics & Forensics** | Holdout KPIs, 7-domain permutation importance, conformal calibration chart, Top-10 predictors, model leaderboard, and a searchable/sortable 32-borough audit table |
| **📘 Guide** | In-app quick-start workflows, statistical glossary, and documented model safety boundaries |

### 📸 Live Platform & API Visual Tour

| 🎛️ Price Studio (Real-Time 3-Engine Inference) | 🚀 What-If Lab (Counterfactual ROI Simulator) |
| :---: | :---: |
| ![Price Studio](app/static/assets/screenshots/02_price_studio.png) | ![What-If Lab](app/static/assets/screenshots/03_what_if_lab.png) |
| **⚔️ Analytics — Forensics & Conformal Calibration** | **🏆 Analytics — Top-10 Predictors & Holdout Leaderboard** |
| ![Analytics Forensics](app/static/assets/screenshots/04_analytics_forensics.png) | ![Analytics Leaderboard](app/static/assets/screenshots/05_analytics_leaderboard.png) |
| **📘 Platform Field Manual & Safety Guardrails** | **⚡ Live OpenAPI 3.1 / Swagger UI (/docs)** |
| ![Platform Guide](app/static/assets/screenshots/06_platform_guide.png) | ![Swagger API Docs](app/static/assets/screenshots/07_api_swagger_docs.png) |

---

## 🔌 Core API Endpoints

Full OpenAPI 3.1 schemas and interactive try-it-out controls are live at [/docs](https://london-rentpulse-ml.fastapicloud.dev/docs) (Swagger UI) and [/redoc](https://london-rentpulse-ml.fastapicloud.dev/redoc):

| Domain | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **Web UI & Health** | `GET /`, `GET /health` | Serves the 5-tab web app and reports service readiness (`115` features, `32` boroughs) |
| **Geospatial Metadata** | `GET /boroughs`, `GET /analytics` | Returns 32-borough coordinates, precomputed 3-tier benchmarks, leaderboard, and simplified GeoJSON |
| **Model Metadata** | `GET /model-info` | Returns locked model card metadata, simplex weights, conformal quantiles, and artifact SHA-256 hash |
| **Live Pricing** | `POST /predict` | Runs 3-engine GBDT inference with ONS/MPS auto-enrichment, 80%/90% conformal bands, and `Hotel room` advisory |
| **Revenue Simulator** | `POST /what-if` | Runs end-to-end ceteris-paribus counterfactual upgrades across all 115 Stage E features |

---

## 🔬 Key Methodological Limitations

- **Cross-Sectional Snapshot vs. Seasonality:** Inside Airbnb reflects listed nightly rates at a single snapshot rather than 365-day seasonal demand elasticity.
- **Wide Multiplicative Intervals:** At 90% marginal coverage (`q90 = 0.557`), intervals span `0.57×` to `1.75×` of the median prediction, reflecting genuine unobserved variance in London short-term rentals.
- **High-Variance `Hotel room` Segment (`n = 15` in Holdout):** Boutique hotel rooms exhibit far higher dispersion (`RMSE £486.22`) than Entire homes (`£120.96`) or Private rooms (`£72.77`). Both the API and Price Studio display an explicit **`Model Advisory`** warning whenever `Hotel room` is selected.
- **Observational Counterfactuals (`POST /what-if`):** Simulated amenity and capacity uplifts represent conditional market associations learned from observational data, not causal treatment effects.

---

## 🔁 Reproducibility (Raw Data to Artifacts)

Heavy raw datasets are excluded from Git via `.gitignore` to keep the repository lightweight. The deployed inference artifacts (`models/`) are included so you can run the API and tests immediately, or reproduce the full training pipeline from scratch:

1. **Download Raw Datasets** into a local `data/raw/` directory:
   - **Inside Airbnb (London):** `listings.csv.gz` and `neighbourhoods.geojson` from [insideairbnb.com/get-the-data](https://insideairbnb.com/get-the-data/).
   - **Metropolitan Police Service (MPS):** 12-month borough-level recorded crime CSV (`MPS Borough Level Crime`) from [London Datastore](https://data.london.gov.uk/).
   - **Office for National Statistics (ONS):** London borough mid-year population estimates from [ons.gov.uk](https://www.ons.gov.uk/).
2. **Execute the Pipeline in Order:**
   ```bash
   # 1. Fuse Inside Airbnb + MPS crime + ONS demographics across 32 boroughs
   python src/data_merger.py

   # 2. Run 5-phase EDA, Stage A->E ablation, GroupKFold CV, calibration & artifact export
   jupyter notebook notebooks/london_price_crime_ml.ipynb

   # 3. Rebuild precomputed 32-borough benchmarks & simplified GeoJSON
   python src/build_dashboard_data.py

   # 4. Verify API endpoints & numerical parity against 25 golden Test vectors
   python -m pytest -v
   ```

---

## ⚡ Quickstart & Deployment

### 1. Local Setup (Python 3.13)
```bash
git clone [https://github.com/MikaelRadan/London-RentPulse-ML.git](https://github.com/MikaelRadan/London-RentPulse-ML.git)
cd London-RentPulse-ML

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn app.api:app --reload
```
Open `http://127.0.0.1:8000/` for the web dashboard or `http://127.0.0.1:8000/docs` for Swagger API docs.

### 2. Cloud Deployment (FastAPI Cloud)
Deployed from the `main` branch to [https://london-rentpulse-ml.fastapicloud.dev](https://london-rentpulse-ml.fastapicloud.dev):
- `.python-version` pins **Python `3.13`** for prebuilt Linux wheels (`catboost`, `xgboost`, `lightgbm`).
- `requirements.txt` includes `fastapi[standard]` for managed production CLI execution (`app.api:app`).
- `LD_LIBRARY_PATH=/tmp` paired with `_ensure_libgomp()` in `app/api.py` symlinks the bundled `libgomp.so.1` so `LightGBM` runs inside minimal Linux containers without system-level `apt` access.

### 3. Docker Deployment (Port `7860`)
```bash
docker build -t london-rentpulse-ml .
docker run -p 7860:7860 london-rentpulse-ml
```
Open `http://127.0.0.1:7860/`.

### 4. Automated Test Suite (`pytest`)
```bash
python -m pytest -v
```
Runs `tests/test_api.py` (`3/3 passed`) validating `/health`, all 32 boroughs, exact numerical parity (`£0.000000` max drift) across 25 frozen Test vectors, monotonicity/conformal ordering checks, and `/what-if` counterfactuals.

---

## 🗂️ Repository Structure

```text
London-RentPulse-ML/
├── .github/workflows/ci.yml               # GitHub Actions CI running pytest on Python 3.13
├── app/
│   ├── __init__.py                        # Package marker for FastAPI Cloud auto-discovery
│   ├── api.py                             # FastAPI entry point, OpenMP bootstrap & static SPA mount
│   └── static/
│       ├── index.html                     # 5-tab interactive web dashboard
│       ├── styles.css                     # Dashboard layout & styling
│       ├── app.js                         # Leaflet GeoJSON map & Apache ECharts integration
│       └── assets/
│           ├── MR_logo_clean.png          # Brand crest
│           └── screenshots/               # 7 live UI & Swagger API screenshots
├── models/
│   ├── london_rentpulse_champion.joblib   # Serialized 3-engine GBDT ensemble + Stage E pipeline
│   ├── borough_context_lookup.json        # ONS 2025 & MPS 12m crime lookup (32 boroughs)
│   ├── dashboard_analytics.json           # Precomputed 32-borough benchmarks & simplified GeoJSON
│   ├── golden_test_vectors.json           # 25 frozen Test vectors for serving parity tests
│   └── model_card_metadata.json           # Locked CV/Test metrics, calibration scalars & SHA-256
├── notebooks/
│   └── london_price_crime_ml.ipynb        # 5-phase research, ablation & holdout evaluation notebook
├── src/
│   ├── __init__.py                        # Core ML package marker
│   ├── features.py                        # LondonFeatureEngineer, FoldQuantileClipper & landmarks
│   ├── inference.py                       # RentPulseEngine, conformal intervals & What-If simulator
│   ├── build_dashboard_data.py            # Offline analytics & GeoJSON builder
│   └── data_merger.py                     # Multi-source Airbnb + MPS + ONS ingestion pipeline
├── tests/
│   └── test_api.py                        # Pytest suite (API + golden parity + What-If)
├── images/                                # 15 EDA, ablation, conformal & explainability figures
├── .python-version                        # Pins Python 3.13 for FastAPI Cloud builder
├── .dockerignore                          # Slim Docker build context rules
├── .gitignore                             # Excludes .venv/, heavy raw data/, caches & OS artifacts
├── Dockerfile                             # Python 3.13-slim container with libgomp1 (port 7860)
├── requirements.txt                       # Version-pinned runtime dependencies
├── README.md                              # Project overview & quickstart (this document)
└── TECHNICAL_REPORT.md                    # Deep-dive engineering & statistical report
```

---

## 📜 License & Data Attribution

- **Source Code:** Released under the **MIT License** (for educational and portfolio use).
- **Inside Airbnb:** Listing data is sourced from [Inside Airbnb](https://insideairbnb.com/) and used in accordance with its public attribution requirements (Creative Commons CC0 1.0 Public Domain Dedication).
- **MPS & ONS Public Data:** Contains public sector information from the **Metropolitan Police Service (MPS)** and **Office for National Statistics (ONS)** licensed under the **Open Government Licence v3.0 (OGL v3.0)**.

---

<div align="center">
  <img src="app/static/assets/MR_logo_clean.png" alt="MR Logo" width="52" />
  <p>Engineered by <strong><a href="https://github.com/MikaelRadan">Mikael Radan</a></strong></p>
</div>