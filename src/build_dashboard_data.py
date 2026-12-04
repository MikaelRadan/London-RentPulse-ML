from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import RentPulseEngine  # noqa: E402

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def _simplify_ring(ring: list[list[float]], max_points: int = 90) -> list[list[float]]:
    """Round coordinates to 4 decimals and downsample dense polygon rings for crisp 60fps rendering."""
    n = len(ring)
    if n <= max_points:
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in ring]
    step = max(1, n // max_points)
    reduced = [[round(float(ring[i][0]), 4), round(float(ring[i][1]), 4)] for i in range(0, n, step)]
    if reduced[-1] != reduced[0]:
        reduced.append(reduced[0])
    return reduced


def _load_simplified_geojson(valid_boroughs: set[str]) -> dict[str, Any] | None:
    """Auto-discover London borough GeoJSON in data/ and return a lightweight version."""
    candidates = sorted(DATA_DIR.rglob("*.geojson")) if DATA_DIR.exists() else []
    for path in candidates:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        features = raw.get("features")
        if not isinstance(features, list) or len(features) < 25:
            continue

        cleaned_features = []
        matched = 0
        for feat in features:
            props = feat.get("properties") or {}
            b_name = None
            for val in props.values():
                if isinstance(val, str) and val.strip() in valid_boroughs:
                    b_name = val.strip()
                    break
            if not b_name:
                continue

            geom = feat.get("geometry") or {}
            g_type = geom.get("type")
            coords = geom.get("coordinates")
            if g_type == "Polygon" and isinstance(coords, list):
                new_coords = [_simplify_ring(ring) for ring in coords]
            elif g_type == "MultiPolygon" and isinstance(coords, list):
                new_coords = [[_simplify_ring(ring) for ring in poly] for poly in coords]
            else:
                continue

            matched += 1
            cleaned_features.append(
                {
                    "type": "Feature",
                    "properties": {"borough": b_name},
                    "geometry": {"type": g_type, "coordinates": new_coords},
                }
            )

        if matched >= 25:
            return {"type": "FeatureCollection", "features": cleaned_features}
    return None


def _pick_context_metric(ctx: dict[str, Any], keywords: tuple[str, ...]) -> tuple[str | None, float | None]:
    for key, val in ctx.items():
        lk = key.lower()
        if any(kw in lk for kw in keywords) and isinstance(val, (int, float)) and not np.isnan(val):
            return key, float(val)
    return None, None


def build_dashboard_analytics() -> Path:
    engine = RentPulseEngine(MODELS_DIR)
    valid_set = set(engine.valid_boroughs)

    borough_records = []
    crime_key_detected = None
    pop_key_detected = None

    for b_name in engine.valid_boroughs:
        b_info = engine.lookup["boroughs"][b_name]
        ctx = b_info.get("context_features", {})

        c_key, c_val = _pick_context_metric(ctx, ("crime_rate", "crime", "offence"))
        p_key, p_val = _pick_context_metric(ctx, ("density", "population", "pop"))
        if c_key and not crime_key_detected:
            crime_key_detected = c_key
        if p_key and not pop_key_detected:
            pop_key_detected = p_key

        # Standardized ceteris-paribus champion predictions for each borough
        pred_private = engine.predict_listing(
            {
                "borough": b_name,
                "room_type": "Private room",
                "property_type": "Private room in home",
                "accommodates": 2,
                "bedrooms": 1.0,
                "beds": 1.0,
                "bathrooms_text": "1 shared bath",
                "amenities": '["Wifi", "Heating", "Essentials"]',
                "minimum_nights": 2,
                "maximum_nights": 90,
            }
        )
        pred_1bed = engine.predict_listing(
            {
                "borough": b_name,
                "room_type": "Entire home/apt",
                "property_type": "Entire rental unit",
                "accommodates": 2,
                "bedrooms": 1.0,
                "beds": 1.0,
                "bathrooms_text": "1 bath",
                "amenities": '["Wifi", "Kitchen", "Washer", "TV", "Dedicated workspace"]',
                "minimum_nights": 2,
                "maximum_nights": 180,
            }
        )
        pred_luxury = engine.predict_listing(
            {
                "borough": b_name,
                "room_type": "Entire home/apt",
                "property_type": "Entire condo",
                "accommodates": 6,
                "bedrooms": 3.0,
                "beds": 3.0,
                "bathrooms_text": "2.5 baths",
                "amenities": '["Wifi", "Kitchen", "Air conditioning", "Dishwasher", "Gym", "Elevator", "Patio or balcony"]',
                "minimum_nights": 3,
                "maximum_nights": 365,
            }
        )

        # Compute rough central distance to Charing Cross (51.5080, -0.1281) in km
        lat1, lon1 = np.radians(b_info["median_latitude"]), np.radians(b_info["median_longitude"])
        lat2, lon2 = np.radians(51.5080), np.radians(-0.1281)
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        dist_center_km = round(float(6371.0 * 2 * np.arcsin(np.sqrt(a))), 2)

        borough_records.append(
            {
                "borough": b_name,
                "n_train_listings": int(b_info["n_train_listings"]),
                "lat": float(b_info["median_latitude"]),
                "lon": float(b_info["median_longitude"]),
                "dist_center_km": dist_center_km,
                "crime_metric": round(c_val, 2) if c_val is not None else None,
                "pop_metric": round(p_val, 2) if p_val is not None else None,
                "context_features": ctx,
                "bench_private_gbp": pred_private["pred_median_gbp"],
                "bench_1bed_gbp": pred_1bed["pred_median_gbp"],
                "bench_1bed_mean_gbp": pred_1bed["pred_mean_gbp"],
                "bench_1bed_pi90": [pred_1bed["pi90_lo_gbp"], pred_1bed["pi90_hi_gbp"]],
                "bench_luxury_gbp": pred_luxury["pred_median_gbp"],
            }
        )

    # Sort boroughs by benchmark 1-bed rate descending for quick leaderboards
    borough_records.sort(key=lambda r: r["bench_1bed_gbp"], reverse=True)
    for rank_i, rec in enumerate(borough_records, start=1):
        rec["price_rank"] = rank_i

    geojson_data = _load_simplified_geojson(valid_set)

    # Verified Phase 4 & Phase 5 benchmark tables (100% locked from notebook outputs)
    sealed_test_leaderboard = [
        {"rank": 1, "model": "Ensemble: Weighted GBDT (Log)", "family": "Ensemble", "cv_rmse": 116.62, "test_rmse": 108.15, "test_mae": 57.09, "test_rmsle": 0.3626, "test_r2": 0.6059, "status": "CHAMPION"},
        {"rank": 2, "model": "LightGBM (Tuned)", "family": "Boosting (Tuned)", "cv_rmse": 116.90, "test_rmse": 108.33, "test_mae": None, "test_rmsle": None, "test_r2": None, "status": "MEMBER (20%)"},
        {"rank": 3, "model": "XGBoost (Tuned)", "family": "Boosting (Tuned)", "cv_rmse": 116.80, "test_rmse": 108.45, "test_mae": None, "test_rmsle": None, "test_r2": None, "status": "MEMBER (44%)"},
        {"rank": 4, "model": "Ensemble: Weighted + Mean Calib", "family": "Ensemble (Calibrated)", "cv_rmse": 115.34, "test_rmse": 108.45, "test_mae": None, "test_rmsle": None, "test_r2": 0.6038, "status": "MEAN CALIB"},
        {"rank": 5, "model": "CatBoost (Tuned)", "family": "Boosting (Tuned)", "cv_rmse": 117.06, "test_rmse": 108.58, "test_mae": None, "test_rmsle": None, "test_r2": None, "status": "MEMBER (36%)"},
        {"rank": 6, "model": "Ridge (L2, alpha=10)", "family": "Linear", "cv_rmse": 123.34, "test_rmse": 113.72, "test_mae": None, "test_rmsle": None, "test_r2": None, "status": "BENCHMARK"},
        {"rank": 7, "model": "Dummy (Median Baseline)", "family": "Baseline", "cv_rmse": 193.61, "test_rmse": 175.77, "test_mae": None, "test_rmsle": None, "test_r2": None, "status": "BASELINE"},
    ]

    conformal_tiers = [
        {"tier": "Budget (≤£100)", "n_test": 3128, "cov80_pct": 80.72, "cov90_pct": 90.35},
        {"tier": "Mid-Range (£100–£175)", "n_test": 2975, "cov80_pct": 78.89, "cov90_pct": 88.74},
        {"tier": "Upper-Mid (£175–£300)", "n_test": 3639, "cov80_pct": 83.35, "cov90_pct": 92.22},
        {"tier": "Luxury (>£300)", "n_test": 2015, "cov80_pct": 80.05, "cov90_pct": 90.72},
    ]

    domain_importance = [
        {"domain": "Size & Capacity", "n_features": 15, "native_gain_pct": 35.41, "delta_rmsle": 0.2746, "delta_rmse_gbp": 52.8},
        {"domain": "Spatial & Landmarks", "n_features": 14, "native_gain_pct": 11.05, "delta_rmsle": 0.0701, "delta_rmse_gbp": 17.7},
        {"domain": "Room & Property", "n_features": 22, "native_gain_pct": 34.67, "delta_rmsle": 0.0650, "delta_rmse_gbp": 7.4},
        {"domain": "Amenities & Luxury", "n_features": 16, "native_gain_pct": 8.71, "delta_rmsle": 0.0327, "delta_rmse_gbp": 5.7},
        {"domain": "MPS Crime & ONS", "n_features": 12, "native_gain_pct": 6.19, "delta_rmsle": 0.0154, "delta_rmse_gbp": 5.2},
        {"domain": "Booking & Host", "n_features": 4, "native_gain_pct": 2.46, "delta_rmsle": 0.0125, "delta_rmse_gbp": 1.9},
        {"domain": "Borough OHE", "n_features": 32, "native_gain_pct": 1.50, "delta_rmsle": 0.0001, "delta_rmse_gbp": 0.1},
    ]

    top_predictors = [
        {"rank": 1, "feature": "entire_home_x_accommodates", "domain": "Size & Capacity", "delta_rmsle": 0.0415},
        {"rank": 2, "feature": "accommodates", "domain": "Size & Capacity", "delta_rmsle": 0.0306},
        {"rank": 3, "feature": "bedrooms", "domain": "Size & Capacity", "delta_rmsle": 0.0289},
        {"rank": 4, "feature": "bathrooms_parsed", "domain": "Size & Capacity", "delta_rmsle": 0.0199},
        {"rank": 5, "feature": "dist_west_end_soho_km", "domain": "Spatial & Landmarks", "delta_rmsle": 0.0128},
        {"rank": 6, "feature": "is_entire_home", "domain": "Room & Property", "delta_rmsle": 0.0113},
        {"rank": 7, "feature": "is_shared_bath", "domain": "Room & Property", "delta_rmsle": 0.0108},
        {"rank": 8, "feature": "minimum_nights", "domain": "Booking & Host", "delta_rmsle": 0.0044},
        {"rank": 9, "feature": "luxury_amenity_score", "domain": "Amenities & Luxury", "delta_rmsle": 0.0038},
        {"rank": 10, "feature": "amenity_count", "domain": "Amenities & Luxury", "delta_rmsle": 0.0032},
    ]

    room_type_audit = [
        {"room_type": "Entire home/apt", "n_test": 7703, "median_gbp": 217.6, "rmse_gbp": 120.96, "status": "CORE SEGMENT"},
        {"room_type": "Private room", "n_test": 4000, "median_gbp": 79.2, "rmse_gbp": 72.77, "status": "CORE SEGMENT"},
        {"room_type": "Shared room", "n_test": 39, "median_gbp": 48.5, "rmse_gbp": 49.65, "status": "NICHE"},
        {"room_type": "Hotel room", "n_test": 15, "median_gbp": 249.0, "rmse_gbp": 486.22, "status": "HIGH VARIANCE"},
    ]

    payload = {
        "schema_version": "1.0.0",
        "model_card": engine.model_card,
        "summary_kpis": {
            "total_listings_modelled": int(engine.model_card["n_train_listings"] + engine.model_card["n_test_listings"]),
            "train_listings": int(engine.model_card["n_train_listings"]),
            "test_listings": int(engine.model_card["n_test_listings"]),
            "unseen_test_hosts": 5761,
            "n_boroughs": 32,
            "n_features": int(engine.model_card["n_features_out"]),
            "test_rmse_gbp": 108.15,
            "test_mae_gbp": 57.09,
            "test_p50_err_gbp": 30.40,
            "test_rmsle": 0.3626,
            "test_r2": 0.6059,
            "within_25_pct": 58.5,
            "within_35_pct": 72.6,
            "within_50_pct": 86.3,
            "cov80_pct": 80.96,
            "cov90_pct": 90.58,
            "boroughs_in_corridor": 27,
            "median_borough_cov90": 90.3,
            "median_borough_rmsle": 0.3538,
            "spearman_lgb_cat": 0.957,
            "spearman_xgb_lgb": 0.726,
            "spearman_xgb_cat": 0.717,
            "crime_metric_label": crime_key_detected or "crime_metric",
            "pop_metric_label": pop_key_detected or "pop_metric",
            "has_geojson": geojson_data is not None,
        },
        "boroughs": borough_records,
        "sealed_test_leaderboard": sealed_test_leaderboard,
        "conformal_tiers": conformal_tiers,
        "domain_importance": domain_importance,
        "top_predictors": top_predictors,
        "room_type_audit": room_type_audit,
        "geojson": geojson_data,
    }

    out_path = MODELS_DIR / "dashboard_analytics.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Built {out_path.name} ({size_kb:.1f} KB) | "
        f"32 boroughs scored | GeoJSON attached: {geojson_data is not None} | "
        f"Crime field: {crime_key_detected} | Pop field: {pop_key_detected}"
    )
    return out_path


if __name__ == "__main__":
    build_dashboard_analytics()