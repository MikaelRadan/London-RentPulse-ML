"""
Leakage-free feature engineering transformer and preprocessing builders for
London Airbnb nightly rent prediction.

Purpose:
    Encapsulate all domain feature engineering inside a scikit-learn compatible
    estimator (`LondonFeatureEngineer`) so every learned statistic (top-K
    property types, fold imputation medians for ratios, and London crime median)
    is fitted strictly inside training folds and reused identically in FastAPI.

Ablation Stages Supported via Boolean Flags:
    - Stage A: Raw deployable Airbnb structural & location fields only
    - Stage B: + Parsed `bathrooms_text` & JSON `amenities` richness/flags
    - Stage C: + Geospatial Haversine landmark distances & radial bearing
    - Stage D: + Structural capacity ratios, missingness flags & interactions
    - Stage E: + MPS crime rates, ONS demographics & crime×centrality (Deployable)
    - Stage F: + Non-deployable historical/post-listing features (Ablation ONLY)
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =============================================================================
# 1. DOMAIN CONSTANTS (LANDMARKS, AMENITY PATTERNS & SCHEMA REGISTRIES)
# =============================================================================

# Major London economic, cultural, and transit landmarks (WGS84 lat, lon)
LONDON_LANDMARKS: dict[str, tuple[float, float]] = {
    "charing_cross": (51.5080, -0.1281),  # Official center of London (Trafalgar Sq)
    "city_bank": (51.5133, -0.0886),      # City of London financial district
    "canary_wharf": (51.5054, -0.0235),   # Canary Wharf business hub
    "west_end_soho": (51.5152, -0.1419),  # Oxford Circus / Mayfair / Soho
    "kings_cross": (51.5308, -0.1238),    # King's Cross / St Pancras Eurostar hub
    "heathrow": (51.4700, -0.4543),       # London Heathrow Airport
}

# Controlled amenity regex patterns validated in Phase 2 (Cell 10)
AMENITY_PATTERNS: dict[str, str] = {
    "has_ac": r"air conditioning|central air|ac unit",
    "has_dishwasher": r"dishwasher",
    "has_washer": r"\bwasher\b|washing machine",
    "has_dryer": r"\bdryer\b",
    "has_gym": r"\bgym\b",
    "has_elevator": r"elevator|lift",
    "has_patio_balcony": r"patio|balcony",
    "has_workspace": r"dedicated workspace",
    "has_self_checkin": r"self check-in",
    "has_free_parking": r"free parking",
    "has_kitchen": r"\bkitchen\b",
    "has_tv": r"\btv\b|hdtv",
    "has_wifi": r"\bwifi\b|wireless internet",
}

# High-lift luxury/comfort amenities summed into a composite score
LUXURY_AMENITY_KEYS: tuple[str, ...] = (
    "has_ac",
    "has_dishwasher",
    "has_dryer",
    "has_gym",
    "has_elevator",
    "has_patio_balcony",
)

# 9 static borough-level MPS crime & ONS Mid-2025 demographic context columns
BOROUGH_CONTEXT_COLS: tuple[str, ...] = (
    "population_2025",
    "density_per_sq_km",
    "crime_total_12m",
    "crime_rate_per_1k",
    "violent_crime_rate_per_1k",
    "property_crime_rate_per_1k",
    "crime_per_sq_km",
    "violent_crime_share",
    "crime_yoy_6m_pct",
)

# Core numeric Airbnb columns retained in Stage A baseline
CORE_RAW_NUMERIC_COLS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "beds",
    "minimum_nights",
    "maximum_nights",
)

# Predefined stage configurations for Phase 3's 5-stage ablation + Full-vs-Deployable audit
ABLATION_STAGE_CONFIGS: dict[str, dict[str, Any]] = {
    "Stage A: Raw Deployable Airbnb": {
        "include_parsed_text": False,
        "include_spatial": False,
        "include_ratios": False,
        "include_crime_context": False,
        "include_non_deployable": False,
    },
    "Stage B: + Parsed Baths & Amenities": {
        "include_parsed_text": True,
        "include_spatial": False,
        "include_ratios": False,
        "include_crime_context": False,
        "include_non_deployable": False,
    },
    "Stage C: + Geospatial Landmarks": {
        "include_parsed_text": True,
        "include_spatial": True,
        "include_ratios": False,
        "include_crime_context": False,
        "include_non_deployable": False,
    },
    "Stage D: + Ratios & Interactions": {
        "include_parsed_text": True,
        "include_spatial": True,
        "include_ratios": True,
        "include_crime_context": False,
        "include_non_deployable": False,
    },
    "Stage E: + MPS Crime & ONS (Deployable)": {
        "include_parsed_text": True,
        "include_spatial": True,
        "include_ratios": True,
        "include_crime_context": True,
        "include_non_deployable": False,
    },
    "Stage F: Full (+ Non-Deployable Audit)": {
        "include_parsed_text": True,
        "include_spatial": True,
        "include_ratios": True,
        "include_crime_context": True,
        "include_non_deployable": True,
    },
}


# =============================================================================
# 2. DETERMINISTIC STATELESS PARSING & SPATIAL HELPERS
# =============================================================================

def haversine_km(
    lat: np.ndarray,
    lon: np.ndarray,
    ref_lat: float,
    ref_lon: float,
) -> np.ndarray:
    """Compute vectorized great-circle Haversine distance (km) to a reference point."""
    lat_r = np.radians(lat.astype(float))
    lon_r = np.radians(lon.astype(float))
    ref_lat_r = np.radians(ref_lat)
    ref_lon_r = np.radians(ref_lon)

    dlat = lat_r - ref_lat_r
    dlon = lon_r - ref_lon_r
    hav_a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(ref_lat_r) * np.cos(lat_r) * np.sin(dlon / 2.0) ** 2
    )
    # Clip to [0, 1] to prevent floating-point rounding above 1.0 inside arcsin
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(hav_a, 0.0, 1.0)))


def parse_amenities_tokens(raw_val: Any) -> list[str]:
    """Parse Inside Airbnb's JSON amenities string (or Python list) into lowercase tokens."""
    if raw_val is None or (not isinstance(raw_val, (list, tuple)) and pd.isna(raw_val)):
        return []
    if isinstance(raw_val, (list, tuple)):
        return [str(item).strip().lower() for item in raw_val if str(item).strip()]
    text = str(raw_val).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip().lower() for item in parsed if str(item).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    # Fallback parser for non-JSON bracketed strings
    return [
        item.strip().strip('"').strip("'").lower()
        for item in text.strip("[]{}").split(",")
        if item.strip()
    ]


def parse_bathroom_text(raw_val: Any) -> tuple[float, int, int]:
    """
    Extract (bathroom_count, is_shared_bath, is_half_bath) from 'bathrooms_text'.

    Returns:
        Tuple of (numeric_count_or_nan, shared_flag_0_or_1, half_bath_flag_0_or_1).
    """
    if raw_val is None or pd.isna(raw_val):
        return np.nan, 0, 0
    txt = str(raw_val).strip().lower()
    is_shared = int("shared" in txt)
    is_half = int("half-bath" in txt or "half bath" in txt)
    if is_half:
        return 0.5, is_shared, 1
    match = re.search(r"(\d+(?:\.\d+)?)", txt)
    bath_num = float(match.group(1)) if match else np.nan
    return bath_num, is_shared, 0


# =============================================================================
# 3. SCIKIT-LEARN COMPATIBLE FEATURE ENGINEERING TRANSFORMER
# =============================================================================

class LondonFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-free feature transformer for London Airbnb rent modeling.

    All data-dependent parameters (`top_property_types_`, ratio denominator
    medians, and London crime median) are learned strictly inside `.fit()` on
    training folds and applied deterministically inside `.transform()`.
    """

    def __init__(
        self,
        include_parsed_text: bool = True,
        include_spatial: bool = True,
        include_ratios: bool = True,
        include_crime_context: bool = True,
        include_non_deployable: bool = False,
        top_property_types: int = 15,
    ) -> None:
        self.include_parsed_text = include_parsed_text
        self.include_spatial = include_spatial
        self.include_ratios = include_ratios
        self.include_crime_context = include_crime_context
        self.include_non_deployable = include_non_deployable
        self.top_property_types = top_property_types

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LondonFeatureEngineer":
        """Learn fold-specific grouping vocabularies and safe denominator medians."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("LondonFeatureEngineer expects a pandas DataFrame input.")

        # 1. Learn top-K property_type categories strictly on the training fold
        if "property_type" in X.columns:
            vc = X["property_type"].fillna("Unknown").astype(str).value_counts()
            self.top_property_types_ = set(vc.head(self.top_property_types).index.tolist())
        else:
            self.top_property_types_ = set()

        # 2. Learn fold-only medians for missing ratio denominators (zero leakage)
        self.bedrooms_median_ = self._safe_median(X, "bedrooms", default=1.0)
        self.beds_median_ = self._safe_median(X, "beds", default=1.0)

        if "bathrooms_text" in X.columns:
            parsed_baths = pd.Series(
                [parse_bathroom_text(v)[0] for v in X["bathrooms_text"]],
                dtype="float64",
            )
            med_b = float(parsed_baths.median())
            self.bathrooms_median_ = 1.0 if np.isnan(med_b) else med_b
        else:
            self.bathrooms_median_ = 1.0

        # 3. Learn fold-only London median crime rate for relative safety centering
        self.crime_rate_median_ = self._safe_median(X, "crime_rate_per_1k", default=100.0)

        # 4. Identify extra non-deployable columns (strictly excluding price & host_id)
        reserved_and_deployable = (
            set(CORE_RAW_NUMERIC_COLS)
            | set(BOROUGH_CONTEXT_COLS)
            | {
                "borough",
                "room_type",
                "property_type",
                "bathrooms_text",
                "amenities",
                "minimum_minimum_nights",
                "maximum_minimum_nights",
                "minimum_maximum_nights",
                "maximum_maximum_nights",
                "minimum_nights_avg_ntm",
                "maximum_nights_avg_ntm",
                "price",
                "host_id",
            }
        )
        self.non_deployable_cols_ = [
            c for c in X.columns if c not in reserved_and_deployable
        ]

        # 5. Cache output schema metadata on a 2-row slice for clean inspection/audits
        sample_out = self._build_features(X.iloc[: min(2, len(X))])
        self.feature_names_out_ = list(sample_out.columns)
        self.numeric_cols_out_ = [
            c for c in self.feature_names_out_ if pd.api.types.is_numeric_dtype(sample_out[c])
        ]
        self.categorical_cols_out_ = [
            c for c in self.feature_names_out_ if c not in self.numeric_cols_out_
        ]
        return self

    @staticmethod
    def _safe_median(df: pd.DataFrame, col: str, default: float) -> float:
        """Compute column median safely with a deterministic fallback."""
        if col not in df.columns:
            return default
        val = float(pd.to_numeric(df[col], errors="coerce").median())
        return default if np.isnan(val) else val

    def _build_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Construct engineered feature DataFrame without mutating input X."""
        out = pd.DataFrame(index=X.index)

        # ---------------------------------------------------------------------
        # STAGE A: Core Deployable Airbnb Fields (Always Included)
        # ---------------------------------------------------------------------
        out["borough"] = X["borough"].fillna("Unknown").astype(str)
        out["room_type"] = X["room_type"].fillna("Unknown").astype(str)

        raw_prop = X["property_type"].fillna("Unknown").astype(str)
        if self.include_ratios:
            # Collapse rare/unseen property types to 'Other' using fold-learned top-K set
            out["property_type_clean"] = raw_prop.where(
                raw_prop.isin(self.top_property_types_), "Other"
            )
        else:
            out["property_type_clean"] = raw_prop

        for col in CORE_RAW_NUMERIC_COLS:
            out[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

        # ---------------------------------------------------------------------
        # STAGE B: Parsed 'bathrooms_text' & JSON 'amenities'
        # ---------------------------------------------------------------------
        baths_parsed = None
        if self.include_parsed_text or self.include_ratios:
            parsed_tuples = [parse_bathroom_text(v) for v in X["bathrooms_text"]]
            baths_parsed = np.array([t[0] for t in parsed_tuples], dtype=float)
            is_shared_bath = np.array([t[1] for t in parsed_tuples], dtype=float)
            is_half_bath = np.array([t[2] for t in parsed_tuples], dtype=float)

        if self.include_parsed_text:
            out["bathrooms_parsed"] = baths_parsed
            out["is_shared_bath"] = is_shared_bath
            out["is_half_bath"] = is_half_bath
            out["bathrooms_missing_flag"] = np.isnan(baths_parsed).astype(float)

            tokens_series = X["amenities"].map(parse_amenities_tokens)
            am_counts = tokens_series.map(len).to_numpy(dtype=float)
            out["amenity_count"] = am_counts
            out["log_amenity_count"] = np.log1p(am_counts)

            joined_am = tokens_series.map(lambda lst: " | ".join(lst))
            for flag_name, pattern in AMENITY_PATTERNS.items():
                out[flag_name] = (
                    joined_am.str.contains(pattern, regex=True).astype(float).to_numpy()
                )

            out["luxury_amenity_score"] = sum(
                out[key].to_numpy() for key in LUXURY_AMENITY_KEYS
            )

        # ---------------------------------------------------------------------
        # STAGE C: Geospatial Haversine Landmark Distances & Radial Bearing
        # ---------------------------------------------------------------------
        dist_center = None
        if self.include_spatial or self.include_crime_context:
            lat_arr = out["latitude"].to_numpy()
            lon_arr = out["longitude"].to_numpy()
            dist_center = haversine_km(lat_arr, lon_arr, *LONDON_LANDMARKS["charing_cross"])

        if self.include_spatial:
            lat_arr = out["latitude"].to_numpy()
            lon_arr = out["longitude"].to_numpy()
            economic_hub_dists = []

            for lm_name, (lm_lat, lm_lon) in LONDON_LANDMARKS.items():
                d_km = haversine_km(lat_arr, lon_arr, lm_lat, lm_lon)
                out[f"dist_{lm_name}_km"] = d_km
                if lm_name != "heathrow":
                    economic_hub_dists.append(d_km)

            # Nearest major central economic/transit hub + radial decay transforms
            out["min_dist_to_hub_km"] = np.min(np.vstack(economic_hub_dists), axis=0)
            out["log_dist_charing_cross"] = np.log1p(dist_center)
            out["is_inner_london_5km"] = (dist_center < 5.0).astype(float)

            # Circular bearing from Central London captures West-vs-East wealth asymmetry
            c_lat, c_lon = LONDON_LANDMARKS["charing_cross"]
            bearing_rad = np.arctan2(
                (lon_arr - c_lon) * np.cos(np.radians(c_lat)),
                lat_arr - c_lat,
            )
            out["radial_angle_sin"] = np.sin(bearing_rad)
            out["radial_angle_cos"] = np.cos(bearing_rad)

        # ---------------------------------------------------------------------
        # STAGE D: Structural Ratios, Missingness Flags & Room-Type Interactions
        # ---------------------------------------------------------------------
        if self.include_ratios:
            acc = np.clip(out["accommodates"].fillna(2.0).to_numpy(), 1.0, None)
            bed_raw = out["bedrooms"].to_numpy()
            beds_raw = out["beds"].to_numpy()

            # Informative missingness flags motivated by Cell 10
            out["bedrooms_missing_flag"] = np.isnan(bed_raw).astype(float)
            out["beds_missing_flag"] = np.isnan(beds_raw).astype(float)

            bed_filled = np.where(np.isnan(bed_raw), self.bedrooms_median_, bed_raw)
            beds_filled = np.where(np.isnan(beds_raw), self.beds_median_, beds_raw)
            bath_filled = np.where(np.isnan(baths_parsed), self.bathrooms_median_, baths_parsed)

            out["is_studio"] = (bed_filled == 0.0).astype(float)
            out["guests_per_bedroom"] = acc / np.maximum(bed_filled, 0.5)
            out["guests_per_bed"] = acc / np.maximum(beds_filled, 1.0)
            out["guests_per_bathroom"] = acc / np.maximum(bath_filled, 0.5)
            out["beds_per_bedroom"] = beds_filled / np.maximum(bed_filled, 0.5)
            out["bathrooms_per_bedroom"] = bath_filled / np.maximum(bed_filled, 0.5)

            min_nights = np.clip(out["minimum_nights"].fillna(1.0).to_numpy(), 0.0, None)
            out["log_minimum_nights"] = np.log1p(min_nights)
            # London short-term vs. monthly (28+ nights) regulatory pricing shift
            out["is_long_stay_min"] = (min_nights >= 28.0).astype(float)

            # Explicit Entire-Home × Capacity slope interaction from Cell 10 Panel A
            is_entire = (out["room_type"] == "Entire home/apt").astype(float).to_numpy()
            out["is_entire_home"] = is_entire
            out["entire_home_x_accommodates"] = is_entire * acc

        # ---------------------------------------------------------------------
        # STAGE E: MPS Crime Rates, ONS Demographics & Safety-Centrality Terms
        # ---------------------------------------------------------------------
        if self.include_crime_context:
            for col in BOROUGH_CONTEXT_COLS:
                if col in X.columns:
                    out[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

            cr = out["crime_rate_per_1k"].to_numpy()
            vcr = out["violent_crime_rate_per_1k"].to_numpy()
            pcr = out["property_crime_rate_per_1k"].to_numpy()

            # Non-linear safety transforms disentangling Cell 8's Crime-Price Paradox
            out["log_crime_rate_per_1k"] = np.log1p(np.clip(cr, 0.0, None))
            out["crime_x_dist_center"] = cr * dist_center
            out["violent_to_property_ratio"] = vcr / (pcr + 1e-6)
            out["crime_vs_london_median"] = cr - self.crime_rate_median_

        # ---------------------------------------------------------------------
        # OPTIONAL STAGE F: Non-Deployable Historical Columns (Ablation ONLY)
        # ---------------------------------------------------------------------
        if self.include_non_deployable and self.non_deployable_cols_:
            for col in self.non_deployable_cols_:
                if col in ("price", "host_id"):
                    continue
                s = X[col]
                if pd.api.types.is_numeric_dtype(s):
                    out[f"nd_{col}"] = pd.to_numeric(s, errors="coerce").astype(float)
                else:
                    s_str = s.astype("string").str.strip()
                    non_null_lower = set(s_str.dropna().str.lower().unique())
                    if non_null_lower and non_null_lower <= {"t", "f"}:
                        out[f"nd_{col}"] = (
                            s_str.str.lower().map({"t": 1.0, "f": 0.0}).astype(float)
                        )
                    elif s_str.notna().any() and (s_str.dropna().str.endswith("%").mean() > 0.5):
                        out[f"nd_{col}"] = pd.to_numeric(
                            s_str.str.rstrip("%"), errors="coerce"
                        ).astype(float)
                    else:
                        out[f"nd_{col}"] = s_str.fillna("Missing").astype(str)

        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw listing DataFrame into engineered model-ready features."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError(
                "LondonFeatureEngineer must be fitted before calling transform()."
            )
        if not isinstance(X, pd.DataFrame):
            raise TypeError("LondonFeatureEngineer expects a pandas DataFrame input.")
        return self._build_features(X)


# =============================================================================
# 4. FOLD-FITTED WINSORIZER & PIPELINE PREPROCESSOR BUILDER (ZERO LEAKAGE)
# =============================================================================

class FoldQuantileClipper(BaseEstimator, TransformerMixin):
    """
    Fold-fitted winsorizer that clips continuous/count numeric columns to
    [lower_q, upper_q] bounds learned strictly on the training fold, while
    leaving binary 0/1 indicator flags completely untouched.
    """

    def __init__(self, lower_q: float = 0.001, upper_q: float = 0.999) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: Any, y: Any = None) -> "FoldQuantileClipper":
        arr = np.asarray(X, dtype=np.float64)
        n_cols = arr.shape[1]
        self.lower_bounds_ = np.full(n_cols, -np.inf, dtype=np.float64)
        self.upper_bounds_ = np.full(n_cols, np.inf, dtype=np.float64)

        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            # Preserve binary 0/1 indicator flags (including rare missingness flags)
            uniq = np.unique(finite)
            if uniq.size <= 2 and set(uniq.tolist()).issubset({0.0, 1.0}):
                continue
            self.lower_bounds_[j] = float(np.quantile(finite, self.lower_q))
            self.upper_bounds_[j] = float(np.quantile(finite, self.upper_q))
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def build_column_preprocessor(
    scale_numeric: bool = False,
    clip_quantiles: tuple[float, float] | None = None,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that dynamically handles any stage output from
    `LondonFeatureEngineer` inside a scikit-learn `Pipeline`.

    Args:
        scale_numeric: Set True for linear models (Ridge/ElasticNet); False for tree models.
        clip_quantiles: Optional (lower_q, upper_q) fold-fitted winsorization bounds applied
            to non-binary numeric features before scaling (guards linear models against
            extreme data-entry outliers such as 30-bedroom private rooms).

    Returns:
        Unfitted `ColumnTransformer` producing dense, NaN-free numeric matrices.
    """
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if clip_quantiles is not None:
        num_steps.append(
            ("clipper", FoldQuantileClipper(lower_q=clip_quantiles[0], upper_q=clip_quantiles[1]))
        )
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(num_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )