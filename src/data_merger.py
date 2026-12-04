"""
Data loading and canonical London Borough alignment utilities.

Purpose:
    Centralize raw dataset loading and cross-source borough name standardization
    across all four project sources:
      1. Inside Airbnb listings (`london_listings.csv`)
      2. MPS Borough-Level Crime (`london_crime.csv`)
      3. ONS Mid-Year 2025 Population (`london_population.csv`)
      4. ONS May 2024 GeoJSON Boundaries (`london_boroughs.geojson`)

Design Principles:
    - Privacy-safe errors: error messages reference relative filenames, never
      local OS user directories.
    - Fail-fast validation: missing files, missing required columns, or
      duplicate geographic keys raise explicit errors immediately.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

# =============================================================================
# 1. CANONICAL GEOGRAPHIC CONSTANTS (32 OFFICIAL MPS LONDON BOROUGHS)
# =============================================================================

# The 32 residential London Boroughs policed by the Metropolitan Police Service.
# Sorted alphabetically for deterministic ordering across tables and maps.
EXPECTED_32_BOROUGHS: tuple[str, ...] = (
    "Barking and Dagenham",
    "Barnet",
    "Bexley",
    "Brent",
    "Bromley",
    "Camden",
    "Croydon",
    "Ealing",
    "Enfield",
    "Greenwich",
    "Hackney",
    "Hammersmith and Fulham",
    "Haringey",
    "Harrow",
    "Havering",
    "Hillingdon",
    "Hounslow",
    "Islington",
    "Kensington and Chelsea",
    "Kingston upon Thames",
    "Lambeth",
    "Lewisham",
    "Merton",
    "Newham",
    "Redbridge",
    "Richmond upon Thames",
    "Southwark",
    "Sutton",
    "Tower Hamlets",
    "Waltham Forest",
    "Wandsworth",
    "Westminster",
)

# Explicit alias table resolving real-world naming differences across UK datasets
# (e.g., '&' vs 'and', hyphenated Thames boroughs, Royal/City prefixes).
BOROUGH_ALIAS_MAP: dict[str, str] = {
    "barking & dagenham": "Barking and Dagenham",
    "barking and dagenham": "Barking and Dagenham",
    "hammersmith & fulham": "Hammersmith and Fulham",
    "hammersmith and fulham": "Hammersmith and Fulham",
    "kensington & chelsea": "Kensington and Chelsea",
    "kensington and chelsea": "Kensington and Chelsea",
    "royal borough of kensington and chelsea": "Kensington and Chelsea",
    "kingston-upon-thames": "Kingston upon Thames",
    "kingston upon thames": "Kingston upon Thames",
    "royal borough of kingston upon thames": "Kingston upon Thames",
    "richmond-upon-thames": "Richmond upon Thames",
    "richmond upon thames": "Richmond upon Thames",
    "city of westminster": "Westminster",
    "westminster, city of": "Westminster",
    "westminster": "Westminster",
    "royal borough of greenwich": "Greenwich",
    "greenwich": "Greenwich",
    "city of london": "City of London",
}

# Precomputed case-insensitive lookup dictionary for O(1) name resolution.
_CANONICAL_LOOKUP: dict[str, str] = {b.lower(): b for b in EXPECTED_32_BOROUGHS}
_CANONICAL_LOOKUP.update(BOROUGH_ALIAS_MAP)

# Non-target geographic labels that are legitimately present in raw files
# and intentionally excluded from the 32-borough modeling scope.
EXCLUDED_AREAS: dict[str, str] = {
    "City of London": "Policed separately by City of London Police (absent from MPS crime data).",
    "Aviation Policing": "Heathrow Airport policing unit, not a residential London Borough.",
    "Unknown": "Unattributed MPS crime records without borough-level geography.",
}

# Required filenames inside data/raw/ for upfront existence validation.
REQUIRED_RAW_FILES: tuple[str, ...] = (
    "london_listings.csv",
    "london_crime.csv",
    "london_population.csv",
    "london_boroughs.geojson",
)


# =============================================================================
# 2. NAME STANDARDIZATION & RAW DATA LOADING
# =============================================================================

def canonicalize_borough(name: Any) -> str | None:
    """
    Standardize a raw London Borough string to its canonical spelling.

    Args:
        name: Raw borough label from any dataset (may be NaN or whitespace-padded).

    Returns:
        Canonical borough name string, or None if the input is missing/empty.
    """
    # Preserve genuine missing values so the audit can detect and count them
    if pd.isna(name):
        return None

    # Collapse repeated internal spaces and strip leading/trailing whitespace
    cleaned = re.sub(r"\s+", " ", str(name).strip())
    if not cleaned:
        return None

    # Remove formal prefix if present (e.g., "London Borough of Camden" -> "Camden")
    cleaned = re.sub(r"^London Borough of\s+", "", cleaned, flags=re.IGNORECASE)

    # Normalize ampersands with or without spaces (e.g., "Barking&Dagenham" -> "barking and dagenham")
    lookup_key = re.sub(r"\s*&\s*", " and ", cleaned.lower())

    # Return canonical form if recognized; otherwise return cleaned text so unexpected labels surface in audits
    return _CANONICAL_LOOKUP.get(lookup_key, cleaned)


def load_raw_sources(raw_dir: Path) -> dict[str, Any]:
    """
    Load all four raw datasets from `data/raw/` and validate their core schema.

    Args:
        raw_dir: Path pointing to the project's `data/raw/` directory.

    Returns:
        Dictionary containing keys: 'listings', 'crime', 'population', and 'geojson'.

    Raises:
        FileNotFoundError: If any mandatory raw dataset is missing.
        ValueError: If any required geographic or target column is missing.
    """
    # 1. Verify all 4 files exist before reading (privacy-safe relative error messages)
    missing_files = [fname for fname in REQUIRED_RAW_FILES if not (raw_dir / fname).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing required files in data/raw/: {missing_files}"
        )

    # 2. Read datasets without mutating raw files on disk
    # low_memory=False prevents mixed-type chunk warnings on the 215 MB Airbnb CSV
    listings_df = pd.read_csv(raw_dir / "london_listings.csv", low_memory=False)
    crime_df = pd.read_csv(raw_dir / "london_crime.csv")
    population_df = pd.read_csv(raw_dir / "london_population.csv")
    with open(raw_dir / "london_boroughs.geojson", "r", encoding="utf-8") as f:
        geojson_data = json.load(f)

    # 3. Validate mandatory schema keys immediately (fail-fast contract)
    if "neighbourhood_cleansed" not in listings_df.columns:
        raise ValueError("london_listings.csv is missing required column: 'neighbourhood_cleansed'")
    if "BOCU" not in crime_df.columns:
        raise ValueError("london_crime.csv is missing required column: 'BOCU'")
    for col in ("borough", "population_2025"):
        if col not in population_df.columns:
            raise ValueError(f"london_population.csv is missing required column: '{col}'")
    if "features" not in geojson_data or not geojson_data["features"]:
        raise ValueError("london_boroughs.geojson has no valid 'features' list")

    return {
        "listings": listings_df,
        "crime": crime_df,
        "population": population_df,
        "geojson": geojson_data,
    }


# =============================================================================
# 3. FOUR-SOURCE GEOGRAPHIC ALIGNMENT AUDIT
# =============================================================================

def audit_borough_alignment(
    listings_df: pd.DataFrame,
    crime_df: pd.DataFrame,
    population_df: pd.DataFrame,
    geojson_data: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Verify 100% alignment of the 32 target London Boroughs across all 4 sources.

    Checks performed:
      - Standardizes borough names across Airbnb, MPS Crime, ONS Population, and GeoJSON.
      - Counts any missing/null borough entries per source.
      - Enforces uniqueness of borough keys in ONS Population and GeoJSON (no silent overwrites).
      - Documents every non-target geographic label and flags any unexpected label.

    Args:
        listings_df: Raw Inside Airbnb DataFrame.
        crime_df: Raw MPS borough crime DataFrame.
        population_df: Cleaned ONS mid-2025 London population DataFrame.
        geojson_data: Reprojected WGS84 London boroughs GeoJSON dictionary.

    Returns:
        Tuple of:
          1. alignment_df: 32-row DataFrame verifying cross-source match for every target borough.
          2. exclusion_df: DataFrame listing all non-target labels and whether each is documented.
          3. missing_summary: Dictionary of null-borough row counts per source.

    Raises:
        ValueError: If duplicate borough keys exist in population or GeoJSON reference tables.
    """
    # 1. Standardize geographic keys across all 4 sources
    airbnb_b = listings_df["neighbourhood_cleansed"].map(canonicalize_borough)
    crime_b = crime_df["BOCU"].map(canonicalize_borough)
    pop_b = population_df["borough"].map(canonicalize_borough)
    geo_b = pd.Series(
        [
            canonicalize_borough(feat.get("properties", {}).get("borough"))
            for feat in geojson_data["features"]
        ],
        dtype="object",
    )

    # 2. Track null/missing borough labels explicitly so nothing is hidden by dropna()
    missing_summary: dict[str, int] = {
        "airbnb_missing_borough": int(airbnb_b.isna().sum()),
        "crime_missing_borough": int(crime_b.isna().sum()),
        "population_missing_borough": int(pop_b.isna().sum()),
        "geojson_missing_borough": int(geo_b.isna().sum()),
    }

    # 3. Guard against duplicate reference keys (prevents silent dict overwrites during merges)
    if pop_b.dropna().duplicated().any():
        dups = pop_b[pop_b.duplicated(keep=False)].unique().tolist()
        raise ValueError(f"Duplicate borough entries found in population data: {dups}")
    if geo_b.dropna().duplicated().any():
        dups = geo_b[geo_b.duplicated(keep=False)].unique().tolist()
        raise ValueError(f"Duplicate borough polygons found in GeoJSON data: {dups}")

    # 4. Aggregate counts and lookup structures per source
    airbnb_counts = airbnb_b.value_counts()
    crime_counts = crime_b.value_counts()
    pop_map = dict(zip(pop_b, population_df["population_2025"]))
    geo_set = set(geo_b.dropna().unique())

    # 5. Build 32-row alignment table for the target MPS boroughs
    alignment_rows = []
    for borough in EXPECTED_32_BOROUGHS:
        in_airbnb = borough in airbnb_counts.index
        in_crime = borough in crime_counts.index
        in_pop = borough in pop_map
        in_geo = borough in geo_set

        alignment_rows.append(
            {
                "borough": borough,
                "airbnb_rows": int(airbnb_counts.get(borough, 0)),
                "crime_rows": int(crime_counts.get(borough, 0)),
                "population_2025": int(pop_map.get(borough, 0)),
                "in_geojson": in_geo,
                "all_4_matched": all([in_airbnb, in_crime, in_pop, in_geo]),
            }
        )
    alignment_df = pd.DataFrame(alignment_rows)

    # 6. Audit all non-target geographic labels observed in any source
    all_observed = (
        set(airbnb_b.dropna().unique())
        | set(crime_b.dropna().unique())
        | set(pop_b.dropna().unique())
        | geo_set
    )
    non_target_areas = sorted(all_observed - set(EXPECTED_32_BOROUGHS))

    exclusion_rows = []
    for area in non_target_areas:
        is_documented = area in EXCLUDED_AREAS
        exclusion_rows.append(
            {
                "excluded_area": area,
                "airbnb_rows": int(airbnb_counts.get(area, 0)),
                "crime_rows": int(crime_counts.get(area, 0)),
                "in_population": area in pop_map,
                "in_geojson": area in geo_set,
                "is_documented": is_documented,
                "reason": EXCLUDED_AREAS.get(area, "UNEXPECTED LABEL — manual review required!"),
            }
        )
    exclusion_df = pd.DataFrame(exclusion_rows)

    return alignment_df, exclusion_df, missing_summary