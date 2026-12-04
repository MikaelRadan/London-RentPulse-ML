<div align="center">

<img src="app/static/assets/MR_logo_clean.png" alt="MR Brand Logo" width="96" />

# 🏙️ London RentPulse ML

### End-to-End Geospatial Rental Pricing, 3-Engine GBDT Ensemble & Distribution-Free Conformal Studio

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production%20API-0F766E?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ensemble](https://img.shields.io/badge/GBDT-XGB%20%2B%20CAT%20%2B%20LGB-9B0E27?style=for-the-badge)](#sealed-test-leaderboard)
[![Conformal](https://img.shields.io/badge/Conformal%20PI-90.6%25%20Verified-2E739B?style=for-the-badge)](#conformal-uncertainty--spatial-fairness)
[![Pytest](https://img.shields.io/badge/Pytest-3%2F3%20Exact%20Parity-14B8A6?style=for-the-badge&logo=pytest&logoColor=white)](#testing--verification)
[![Docker](https://img.shields.io/badge/Docker-Ready%20(Port%207860)-2496ED?style=for-the-badge&logo=docker&logoColor=white)](#docker-deployment)

**[🚀 Live Interactive Demo](https://<your-live-url>)** · **[📖 Live API Docs (Swagger)](https://<your-live-url>/docs)** · **[🔬 Model Forensics](#sealed-test-leaderboard)** · **[⚡ Quick Start](#quick-start)**

</div>

---

## 🎯 Executive Summary

**London RentPulse ML** is a production-grade geospatial machine learning system and bespoke interactive web application for pricing London short-term rentals across all **32 official London boroughs**.

Fusing **58,971 Inside Airbnb listings** with official **Metropolitan Police Service (MPS)** 12-month crime records and **Office for National Statistics (ONS)** 2025 borough demographics, the system pairs a strictly host-disjoint, zero-leakage **3-Engine GBDT Ensemble** (`XGBoost + CatBoost + LightGBM`) with **multiplicative conformal prediction intervals** and a custom real-time **FastAPI + Leaflet + Apache ECharts** web studio.

### Key Verified Highlights (One-Time Unsealed Test Audit)
* **Zero-Leakage Generalization:** Evaluated once on **11,757 listings across 5,761 completely unseen hosts** (`0` host overlap between train and test), achieving **£108.15 Test RMSE** (`-38.3%` vs. baseline) and beating its own 5-Fold GroupKFold CV (`£116.62`).
* **Calibrated Uncertainty:** Distribution-free multiplicative conformal bands hit **80.96%** (target `80%`) and **90.58%** (target `90%`) verified coverage across Budget, Mid-Range, Upper-Mid, and Luxury tiers.
* **32-Borough Spatial Fairness:** **27 of 32 London boroughs** fall inside the `[85%–95%]` 90% coverage corridor (median borough coverage **90.3%**, median RMSLE **0.3538**).
* **Production Parity & Speed:** Bit-for-bit inference parity (**£0.000000 max drift** across 25 golden test vectors), SHA-256 artifact integrity, and sub-50 ms FastAPI inference.
* **Responsible AI Guardrails:** Automatically surfaces a **Model Advisory** banner for the low-support, high-variance `Hotel room` segment (`n = 15` in Test, RMSE `£486.22`).

---

## 🖥️ Bespoke Interactive Web Application

Built directly on top of **FastAPI** (HTML5, custom Obsidian-Crimson CSS, Leaflet Dark OSM + GeoJSON, and Apache ECharts) with zero page reloads across **5 integrated workspaces**:

| Module | Capabilities |
| :--- | :--- |
| **🗺️ Live Map** | Full-screen dark London choropleth with real 32-borough GeoJSON boundaries, direct 32-borough jump selector, live **Borough Inspector**, and 4 color-coded map layers (**1-Bed Price**, **Luxury 3-Bed**, **MPS Crime 12m**, **Inventory Density**). |
| **🎛️ Price Studio** | Real-time pricing (`POST /predict`) with automatic ONS/MPS borough enrichment, Recommended Median vs. Calibrated Mean (`α = 1.0723`), zero-overlap 80%/90% conformal bands, 3-Engine concentric consensus ring, and dynamic pricing insights. |
| **🚀 What-If Lab** | End-to-end counterfactual revenue simulator (`POST /what-if`) recalculating all 115 Stage E interactions to quantify nightly, monthly (`+20 nights`), and annual (`+240 nights`) ROI for host upgrades (AC, Luxury Bundle, capacity expansion). |
| **⚔️ Analytics & Forensics** | Executive Sparkline KPIs, 7-Domain permutation importance, price-tier conformal calibration chart, color-synced Top-10 predictors, Sealed Test Leaderboard, and a searchable/sortable 32-borough market & crime ledger. |
| **📘 Interactive Guide** | Built-in Field Manual with quick-jump module buttons, 15-second workflows, statistical glossary, and documented model safety boundaries. |

---

## 🏆 Sealed Test Leaderboard

All Phase 4 architectures were locked via **5-Fold Host-Grouped Cross-Validation (`GroupKFold`)** before touching the sealed holdout set (`n = 11,757` listings, `5,761` unseen hosts):

| Rank | Model Architecture | Family | 5-Fold CV RMSE | Sealed Test RMSE | CV → Test Gap | Role / Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Ensemble: Weighted GBDT (Log)** | **Ensemble** | **£116.62** | **£108.15** | **-£8.47** | **CHAMPION** |
| #2 | LightGBM (SlowReg63 Tuned) | Boosting (Tuned) | £116.90 | £108.33 | -£8.57 | Member (`20%`) |
| #3 | XGBoost (Lossguide63 Tuned) | Boosting (Tuned) | £116.80 | £108.45 | -£8.35 | Member (`44%`) |
| #4 | Ensemble: Weighted + Mean Calib (`α=1.0723`) | Ensemble (Calib) | £115.34 | £108.45 | -£6.89 | Mean Revenue Est. |
| #5 | CatBoost (DeepDepth8 Tuned) | Boosting (Tuned) | £117.06 | £108.58 | -£8.48 | Member (`36%`) |
| #6 | Ridge (`L2, alpha=10`) | Linear | £123.34 | £113.72 | -£9.62 | Linear Benchmark |
| #7 | Dummy (Median Baseline) | Baseline | £193.61 | £175.77 | -£17.84 | Floor Baseline |

**Additional Champion Sealed Test Metrics:** `MAE £57.09` · `Median Abs Error £30.40` · `RMSLE 0.3626` · `R² 0.6059` · `58.5% within ±25%` · `86.3% within ±50%`.

---

## 🛡️ Conformal Uncertainty & Spatial Fairness

Instead of symmetric additive error bars that break across London's wide price spectrum, residuals are calibrated in log-space (`q80 = 0.413`, `q90 = 0.557`) so interval widths scale multiplicatively with property tier:

| Price Tier | Sealed Test `n` | 80% PI Coverage (Target 80%) | 90% PI Coverage (Target 90%) |
| :--- | :---: | :---: | :---: |
| **Budget (`≤ £100`)** | 3,128 | 80.72% | 90.35% |
| **Mid-Range (`£100 – £175`)** | 2,975 | 78.89% | 88.74% |
| **Upper-Mid (`£175 – £300`)** | 3,639 | 83.35% | 92.22% |
| **Luxury (`> £300`)** | 2,015 | 80.05% | 90.72% |
| **Overall Sealed Test** | **11,757** | **80.96%** | **90.58%** |

---

## 🧠 Feature Engineering & Explainability (115 Stage E Features)

Out-of-sample permutation importance on the 11,757 unseen-host listings confirms that engineered structural interactions and spatial landmark distances dominate pricing signal:

| Domain | Features | Native Gain Share | Out-of-Sample ΔRMSLE | Out-of-Sample ΔRMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Size & Capacity** | 15 | 35.41% | **+0.2746** | **+£52.8** |
| **Spatial & Landmarks** | 14 | 11.05% | +0.0701 | +£17.7 |
| **Room & Property** | 22 | 34.67% | +0.0650 | +£7.4 |
| **Amenities & Luxury** | 16 | 8.71% | +0.0327 | +£5.7 |
| **MPS Crime & ONS** | 12 | 6.19% | +0.0154 | +£5.2 |
| **Booking & Host** | 4 | 2.46% | +0.0125 | +£1.9 |
| **Borough One-Hot** | 32 | 1.50% | +0.0001 | +£0.1 |

> **Top #1 Predictor:** The engineered interaction `entire_home_x_accommodates` (`+0.0415 ΔRMSLE`) ranks #1 across all 115 features, with strong cross-family agreement (`LightGBM–CatBoost Spearman r = 0.957`).

---

## 📊 Research & Forensics Visual Gallery

### 1. Sealed Test Unsealing & Generalization
![Sealed Test Unsealing and Generalization](images/11_test_set_unsealing_and_generalization.png)

### 2. London Geospatial Price & Crime Maps
![London Geospatial Price and Crime Maps](images/03_london_geospatial_price_and_crime_maps.png)

### 3. Global Explainability & Out-of-Sample Permutation Importance
![Global Explainability and Permutation Importance](images/14_global_explainability_and_permutation_importance.png)

### 4. Geographic & Subgroup Fairness Across 32 Boroughs
![Geographic and Subgroup Fairness](images/13_geographic_and_subgroup_fairness.png)

<details>
<summary><strong>📂 Click to expand all 11 additional EDA, Ablation, Conformal & Residual Forensics charts</strong></summary>

<br/>

| Stage | Visualization |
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

## 🏗️ Repository Architecture

```text
London-RentPulse-ML/
├── app/
│   ├── api.py                        # FastAPI server (inference, what-if, analytics & static UI)
│   └── static/
│       ├── index.html                # 5-tab bespoke Obsidian-Crimson web application
│       ├── styles.css                # Glassmorphism, spotlight hover & ROG palette styles
│       ├── app.js                    # Leaflet dark OSM map, GeoJSON & Apache ECharts engine
│       └── assets/
│           └── MR_logo_clean.png     # Brand emblem
├── models/
│   ├── london_rentpulse_champion.joblib  # Serialized 3-engine ensemble + Stage E pipeline
│   ├── borough_context_lookup.json       # ONS 2025 & MPS 12m crime lookup for 32 boroughs
│   ├── dashboard_analytics.json          # Precomputed 32-borough benchmarks & simplified GeoJSON
│   ├── golden_test_vectors.json          # 25 sealed test vectors for exact parity CI verification
│   └── model_card_metadata.json          # Locked metrics, calibration scalars & SHA-256 metadata
├── notebooks/
│   └── london_price_crime_ml.ipynb       # Complete 5-phase research, ablation & audit notebook
├── src/
│   ├── features.py                       # LondonFeatureEngineer, FoldQuantileClipper & landmarks
│   ├── inference.py                      # Production RentPulseEngine & counterfactual simulator
│   ├── build_dashboard_data.py           # Deterministic analytics & GeoJSON builder
│   └── data_merger.py                    # Multi-source Airbnb + MPS + ONS ingestion pipeline
├── tests/
│   └── test_api.py                       # Automated pytest suite (API + exact golden parity)
├── images/                               # 15 publication-grade EDA, CV & forensics figures
├── Dockerfile                            # Production Python 3.13-slim container (port 7860)
├── requirements.txt                      # Exact pinned production dependencies
└── README.md
```

---

## 📡 API Reference

Interactive Swagger documentation is available live at **[`/docs`](https://<your-live-url>/docs)** (or `http://127.0.0.1:8000/docs` locally).

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the bespoke interactive 5-tab web application |
| `GET` | `/health` | Service readiness, feature count (`115`), and borough coverage (`32`) |
| `GET` | `/boroughs` | List of all 32 official London boroughs with median coordinates |
| `GET` | `/model-info` | Full locked model card metadata, calibration scalars, and SHA-256 audit |
| `GET` | `/analytics` | Precomputed 32-borough benchmarks, leaderboard, domain importance & GeoJSON |
| `POST` | `/predict` | Real-time 3-engine ensemble pricing + 80%/90% conformal bands + safety advisory |
| `POST` | `/what-if` | End-to-end counterfactual revenue uplift simulation for host upgrades |

---

## ⚡ Quick Start

### 1. Local Setup (Python 3.13)
```bash
git clone [https://github.com/](https://github.com/)<MikaelRadan>/London-RentPulse-ML.git
cd London-RentPulse-ML

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.api:app --reload
```
Open **`http://127.0.0.1:8000/`** in your browser (or **`http://127.0.0.1:8000/docs`** for Swagger UI).

### 2. Docker Deployment
```bash
docker build -t london-rentpulse-ml .
docker run -p 7860:7860 london-rentpulse-ml
```
Open **`http://127.0.0.1:7860/`**.

### 3. Testing & Verification
```bash
pytest -v
```
Verifies API health, all 32 boroughs, **bit-for-bit golden vector parity (`£0.000000` drift)**, monotonicity checks, and What-If counterfactual responses.

---

## 👤 Author

**MR** — Machine Learning & Full-Stack Data Engineering
* **GitHub:** `https://github.com/<MikaelRadan>`
* **Data Sources:** Inside Airbnb (London), Metropolitan Police Service (MPS Recorded Crime), Office for National Statistics (ONS UK).