# 📄 Technical Report — London RentPulse ML

**Project:** End-to-End Geospatial Short-Term Rental Pricing, 3-Engine GBDT Ensemble & Distribution-Free Conformal Studio  
**Scope:** 32 Official London Boroughs · 58,971 Listings · Inside Airbnb + MPS Crime + ONS 2025 Fusion  
**Audit Status:** One-Time Unsealed Holdout Verified (`0` Host Overlap) · Bit-for-Bit Production Parity (`£0.000000` Max Drift)

---

## 1. Problem Formulation & Anti-Leakage Protocol

Short-term rental pricing in London exhibits severe right-skewness, sharp micro-geographic price gradients, and heavy **multi-listing host concentration**. A naive random train/test split leaks host-specific pricing policies, property templates, and near-duplicate units across folds, producing artificially optimistic cross-validation scores that collapse in production.

To enforce aviation-grade scientific rigor, **London RentPulse ML** enforces three strict anti-leakage guarantees from ingestion through deployment:

1. **Host-Disjoint Partitioning (`GroupKFold`):** All 58,971 listings are partitioned strictly by `host_id`. The sealed holdout Test set (`n = 11,757` listings across `5,761` unique hosts) has **zero host overlap** with the 5-Fold CV development set (`n = 47,214` listings).
2. **One-Time Sealed Holdout Unsealing:** Feature ablation, target transformations, hyperparameter tuning, simplex ensemble weights, Jensen calibration scalars, and conformal quantiles are locked exclusively on out-of-fold (OOF) CV predictions. The Test set is unsealed **exactly once** for final auditing.
3. **Fold-Isolated Preprocessing:** Winsorization and quantile clipping are encapsulated inside a custom scikit-learn transformer (`FoldQuantileClipper` in `src/features.py`) fitted strictly inside each training fold, eliminating distribution leakage.

![Host Concentration and Feature Correlations](images/05_host_concentration_and_feature_correlations.png)

---

## 2. Multi-Source Data Fusion & The Crime–Price Paradox

Airbnb listing attributes alone cannot explain London's neighborhood-level socioeconomic dynamics. `src/data_merger.py` deterministically fuses three authoritative datasets across all **32 official London boroughs**:

| Source | Granularity | Key Signals Extracted |
| :--- | :--- | :--- |
| **Inside Airbnb (London)** | Listing-level (`n = 58,971`) | Coordinates, room/property taxonomy, capacity, parsed bathroom structure, amenity arrays, booking constraints |
| **Metropolitan Police Service (MPS)** | Borough-level (12-month rolling) | Total recorded offences (`crime_total_12m`), category-level crime density & per-capita crime rates |
| **Office for National Statistics (ONS)** | Borough-level (2025) | Mid-year population (`population_2025`), residential density, socio-demographic context |

### Empirical Finding: The Crime–Price Paradox
Raw borough-level correlation shows a counter-intuitive **positive** relationship between recorded crime volume and nightly price (e.g., Westminster combines `#2` highest 1-bed benchmark pricing at `£195/night` with `74,446` annual MPS offences). This is driven by **commercial footfall and central tourism density** acting as a confounder. Once spatial distance to Central London landmarks (`dist_west_end_soho_km`, Charing Cross, Canary Wharf, Heathrow, etc.) is conditioned in the model, the GBDT ensemble properly disentangles urban centrality from localized neighborhood risk.

![Crime Price Paradox across 32 Boroughs](images/02_crime_price_paradox_32_boroughs.png)

---

## 3. Five-Stage Feature Engineering & Ablation (`Stage E` · 115 Features)

All feature generation is centralized in `LondonFeatureEngineer` (`src/features.py`) so notebook research and FastAPI real-time inference execute the **exact same code path**. Features were validated incrementally across a 5-stage `GroupKFold` ablation (`Stage A → Stage E`), retaining only transformations that demonstrably improved OOF error:

| Domain | Features | Engineered Signals & Rationale |
| :--- | :---: | :--- |
| **Size & Capacity** | 15 | `accommodates`, `bedrooms`, `beds`, parsed `bathrooms_parsed`, density ratios (`guests_per_bedroom`, `beds_per_guest`), and cross-terms (`entire_home_x_accommodates`) |
| **Spatial & Landmarks** | 14 | Haversine distances to `LONDON_LANDMARKS` (West End/Soho, City, Canary Wharf, Heathrow, major transit hubs), radial centrality, coordinate projections |
| **Room & Property** | 22 | `is_entire_home`, `is_shared_bath`, private/shared/hotel indicators, grouped property taxonomy encodings |
| **Amenities & Luxury** | 16 | Regex-driven `AMENITY_PATTERNS` flags (AC, Dishwasher, Gym, Elevator, Balcony, Dedicated Workspace, Parking), total `amenity_count`, composite `luxury_amenity_score` |
| **MPS Crime & ONS** | 12 | Borough-level crime volume, normalized rates, population density, and contextual lookups (`models/borough_context_lookup.json`) |
| **Booking & Host** | 4 | `minimum_nights`, `maximum_nights`, stay-flexibility ratios and log-transformed night bounds |
| **Borough One-Hot** | 32 | Explicit indicator matrix covering all 32 official London boroughs |
| **Total (`Stage E`)** | **115** | Locked production feature schema verified via `model_card_metadata.json` |

![5-Stage Feature Ablation on GroupKFold CV](images/06_feature_ablation_5stage_cv.png)

---

## 4. Target Transformation, Model Tournament & 3-Engine Simplex Ensemble

### 4.1 Log-Space Optimization & Post-`expm1` Jensen Calibration
Nightly Airbnb prices span more than two orders of magnitude and exhibit heavy right-tail skewness. Training directly on raw GBP (`£`) causes squared-error gradients to overfit luxury outliers at the expense of the mass market.

* **Primary Objective (Median Point Estimate):** All models train on $z = \ln(1 + y)$ and invert via $\hat{y}_{\text{median}} = \exp(\hat{z}) - 1$. Under symmetric log-space residuals, this yields the conditional **median** nightly rate—optimal for competitive booking velocity and minimizing RMSLE/MAE.
* **Revenue Expectation Correction (Calibrated Mean):** By Jensen's inequality, $\mathbb{E}[\exp(Z)] \ge \exp(\mathbb{E}[Z])$. For expected-revenue forecasting, a multiplicative scalar **$\alpha = 1.0723$** is calibrated strictly on OOF CV predictions:
  $$\hat{y}_{\text{mean}} = \alpha \cdot \hat{y}_{\text{median}}$$

### 4.2 Simplex Blending Across 3 Orthogonal GBDT Families
Following an 11-family model tournament spanning linear, kernel, bagged, and boosted estimators, the top three tuned gradient boosting engines—each using distinct tree-growth mechanics—were blended in log-space via constrained simplex optimization:

$$\hat{z}_{\text{ens}} = 0.44\,\hat{z}_{\text{XGB}} + 0.36\,\hat{z}_{\text{CAT}} + 0.20\,\hat{z}_{\text{LGB}}$$

* **XGBoost (`44%`):** `Lossguide63` tuned leaf-wise histogram growth with strong L2 regularization.
* **CatBoost (`36%`):** `DeepDepth8` oblivious (symmetric) trees providing structural resistance to high-order interaction overfitting.
* **LightGBM (`20%`):** `SlowReg63` low-learning-rate regularized leaf-wise trees.

### 4.3 Sealed Holdout Verification (`n = 11,757` Unseen-Host Listings)

| Rank | Model Architecture | 5-Fold CV RMSE | Sealed Test RMSE | CV → Test Gap | Notes |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Ensemble: Weighted GBDT (Log)** | **£116.62** | **£108.15** | **-£8.47** | **Production Champion (`-38.3%` vs Dummy)** |
| #2 | LightGBM (`SlowReg63 Tuned`) | £116.90 | £108.33 | -£8.57 | Simplex member (`20%`) |
| #3 | XGBoost (`Lossguide63 Tuned`) | £116.80 | £108.45 | -£8.35 | Simplex member (`44%`) |
| #4 | Ensemble + Mean Calibration (`α=1.0723`) | £115.34 | £108.45 | -£6.89 | Expected-revenue estimator (`R² = 0.6038`) |
| #5 | CatBoost (`DeepDepth8 Tuned`) | £117.06 | £108.58 | -£8.48 | Simplex member (`36%`) |
| #6 | Ridge (`L2, alpha=10`) | £123.34 | £113.72 | -£9.62 | Linear benchmark |
| #7 | Dummy (Median Baseline) | £193.61 | £175.77 | -£17.84 | Floor baseline |

**Champion Sealed Test Error Distribution:**
* **RMSE:** `£108.15` | **MAE:** `£57.09` | **Median Abs Error (`P50`):** `£30.40`
* **RMSLE:** `0.3626` | **$R^2$:** `0.6059`
* **Relative Accuracy Bands:** `58.5%` within `±25%` · `72.6%` within `±35%` · `86.3%` within `±50%`

![Sealed Test Unsealing and Generalization](images/11_test_set_unsealing_and_generalization.png)

---

## 5. Distribution-Free Multiplicative Conformal Uncertainty

Standard additive prediction intervals ($\hat{y} \pm q$) fail catastrophically on real estate data: a fixed `±£120` band produces nonsensical negative lower bounds for a `£65` private room while drastically under-covering a `£600` Kensington luxury apartment.

We implement **split/OOF multiplicative conformal prediction** in log-space. Using OOF absolute log-residuals $r_i = |\ln(1 + y_i) - \hat{z}_i|$ on host-disjoint folds, we extract empirical quantiles **`q80 = 0.413`** and **`q90 = 0.557`**. For any new listing, the guaranteed positive, scale-adaptive conformal interval is:

$$\text{PI}_{1-\alpha}(x) = \Big[\max\!\big(0,\;\exp(\hat{z}(x) - q_{1-\alpha}) - 1\big),\;\; \exp(\hat{z}(x) + q_{1-\alpha}) - 1\Big]$$

### Verified Coverage Across Price Tiers (Sealed Test)

| Price Tier | Sealed Test `n` | 80% PI Coverage (Target 80%) | 90% PI Coverage (Target 90%) | Calibration Drift |
| :--- | :---: | :---: | :---: | :---: |
| **Budget (`≤ £100`)** | 3,128 | 80.72% | 90.35% | `+0.35 pp` (90%) |
| **Mid-Range (`£100 – £175`)** | 2,975 | 78.89% | 88.74% | `-1.26 pp` (90%) |
| **Upper-Mid (`£175 – £300`)** | 3,639 | 83.35% | 92.22% | `+2.22 pp` (90%) |
| **Luxury (`> £300`)** | 2,015 | 80.05% | 90.72% | `+0.72 pp` (90%) |
| **Overall Sealed Test** | **11,757** | **80.96%** | **90.58%** | **`+0.96 / +0.58 pp`** |

![Multiplicative Conformal Prediction Intervals](images/10_conformal_prediction_intervals.png)

---

## 6. Global Explainability, Counterfactual Simulation & Fairness Audit

### 6.1 Out-of-Sample Permutation Importance & Cross-Model Consensus
Native tree gain can overstate high-cardinality features. We audit feature importance via **out-of-sample permutation degradation** ($\Delta\text{RMSLE}$ and $\Delta\text{RMSE}$) directly on the 11,757 unseen-host Test listings:

* **Domain Hierarchy:** `Size & Capacity` (`+0.2746 ΔRMSLE`, `+£52.8 ΔRMSE`) dominates, followed by `Spatial & Landmarks` (`+0.0701`, `+£17.7`), `Room & Property` (`+0.0650`, `+£7.4`), `Amenities & Luxury` (`+0.0327`, `+£5.7`), and `MPS Crime & ONS` (`+0.0154`, `+£5.2`).
* **Top Engineered Signal:** The custom interaction `entire_home_x_accommodates` (`+0.0415 ΔRMSLE`) ranks **`#1` out of 115 features**, outperforming raw `accommodates` (`#2`, `+0.0306`), `bedrooms` (`#3`, `+0.0289`), `bathrooms_parsed` (`#4`, `+0.0199`), and `dist_west_end_soho_km` (`#5`, `+0.0128`).
* **Cross-Architecture Agreement:** Feature ranking consensus across tree families is exceptionally stable (`LightGBM–CatBoost Spearman r = 0.957`; `XGBoost–LightGBM r = 0.726`; `XGBoost–CatBoost r = 0.717`).

![Global Explainability and Permutation Importance](images/14_global_explainability_and_permutation_importance.png)

### 6.2 Spatial Equity & Subgroup Guardrails
* **32-Borough Fairness:** Across all 32 official London boroughs, **27 / 32** achieve 90% conformal coverage inside the strict `[85%–95%]` equity corridor (median borough coverage `90.3%`, median borough RMSLE `0.3538`).
* **Subgroup Audit & Responsible AI Guardrail:**

| Room Segment | Sealed Test `n` | Median Price | Sealed Test RMSE | Production Policy |
| :--- | :---: | :---: | :---: | :--- |
| **Entire home/apt** | 7,703 | £217.6 | £120.96 | Core production segment |
| **Private room** | 4,000 | £79.2 | £72.77 | Core production segment |
| **Shared room** | 39 | £48.5 | £49.65 | Niche segment |
| **Hotel room** | 15 | £249.0 | £486.22 | **Automatic `Model Advisory` warning banner in API & UI** |

![Geographic and Subgroup Fairness](images/13_geographic_and_subgroup_fairness.png)

### 6.3 End-to-End Counterfactual Simulator (`POST /what-if`)
Rather than computing linear partial derivatives that ignore interaction terms, `RentPulseEngine.simulate_what_if()` mutates the raw listing payload (e.g., adding Air Conditioning, Luxury Amenity Bundle, expanding capacity, or relaxing minimum nights) and re-runs the entire 115-feature Stage E pipeline through all three GBDT engines to deliver true ceteris-paribus nightly, monthly (`20 nights/mo`), and annual (`240 nights/yr`) ROI estimates.

---

## 7. Production Architecture, Parity Locks & Verification

### 7.1 System Stack
* **Inference & API Layer (`app/api.py`, `src/inference.py`):** FastAPI + Pydantic v2 schema validation, serving real-time `/predict` and `/what-if` endpoints in under `50 ms`, with automatic borough-level ONS/MPS enrichment via `models/borough_context_lookup.json`.
* **Deterministic Analytics Cache (`src/build_dashboard_data.py`):** Pre-scores all 32 boroughs across 3 standardized benchmarks (`Private Room`, `1-Bed Flat`, `3-Bed Luxury`), simplifies London borough GeoJSON polygons for 60 fps rendering, and outputs a compact `392.8 KB` `models/dashboard_analytics.json` served via `GET /analytics`.
* **Bespoke Frontend (`app/static/`):** Zero-build HTML5/CSS3/Vanilla JS studio with Leaflet Dark OSM + GeoJSON choropleth and Apache ECharts across 5 workspaces (`Live Map`, `Price Studio`, `What-If Lab`, `Analytics`, `Guide`).

### 7.2 Automated Parity & Containerization
* **Golden Vector Exact Parity (`tests/test_api.py`):** Verifies `/health`, `/boroughs`, monotonicity constraints, `/what-if` behavior, and **25 frozen golden Test vectors** (`models/golden_test_vectors.json`), asserting bit-for-bit equality (`£0.000000` max drift) between training notebook predictions and live FastAPI responses (`3/3 passed` in `~4.3s`).
* **Artifact Integrity & Packaging:** Pinned exact production dependencies (`requirements.txt`), lightweight `.gitignore` / `.dockerignore` excluding raw local datasets (`data/`), and a slim `python:3.13-slim` `Dockerfile` with `libgomp1` exposed on port `7860` for zero-friction cloud deployment.

---

## 8. Known Limitations & Future Engineering Roadmap

1. **Temporal Seasonality:** Inside Airbnb snapshots capture cross-sectional listing prices rather than dynamic calendar pricing (peak summer vs. winter or major London events). Integrating 365-day calendar availability time-series would capture seasonal elasticity.
2. **Visual & Textual Signals:** Adding multimodal embeddings (listing photography aesthetics via vision encoders and host description sentiment/NLP) could explain residual variance within identical structural brackets.
3. **Hotel Room Specialization:** Because boutique hotel pricing behaves fundamentally differently from residential short-term rentals (`n = 15` in Test), separating hotel inventory into a dedicated model or filtering it upstream is recommended for commercial deployment.