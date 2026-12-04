from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def _safe_expm1(z: np.ndarray) -> np.ndarray:
    return np.expm1(np.clip(z, 0.0, 10.0))


def _append_amenities(raw_amenities: str | None, items: list[str]) -> str:
    quoted = ", ".join(f'"{it}"' for it in items)
    s = "" if raw_amenities is None else str(raw_amenities).strip()
    if s.endswith("]") and len(s) > 2:
        return s[:-1] + f", {quoted}]"
    if s in ("", "[]"):
        return f"[{quoted}]"
    return s + f", {quoted}"


class RentPulseEngine:
    """Standalone zero-notebook inference engine for London RentPulse ML."""

    def __init__(self, models_dir: Path | str = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.bundle = joblib.load(self.models_dir / "london_rentpulse_champion.joblib")
        self.lookup = json.loads(
            (self.models_dir / "borough_context_lookup.json").read_text(encoding="utf-8")
        )
        self.model_card = json.loads(
            (self.models_dir / "model_card_metadata.json").read_text(encoding="utf-8")
        )
        self.raw_input_columns: list[str] = list(self.bundle["raw_input_columns"])
        self.valid_boroughs: list[str] = sorted(self.lookup["boroughs"].keys())

    def enrich_payload(self, user_payload: dict[str, Any]) -> pd.DataFrame:
        """Enrich a lightweight listing dict with ONS/MPS borough context & median coordinates."""
        borough = user_payload.get("borough")
        if borough not in self.lookup["boroughs"]:
            raise ValueError(
                f"Unknown London borough '{borough}'. Must be one of {len(self.valid_boroughs)} official boroughs."
            )

        b_info = self.lookup["boroughs"][borough]
        row: dict[str, Any] = {col: np.nan for col in self.raw_input_columns}

        # Inject ONS/MPS contextual features
        for ctx_col, ctx_val in b_info["context_features"].items():
            if ctx_col in row and ctx_val is not None:
                row[ctx_col] = ctx_val

        # Default coordinates to borough median unless user specifies exact lat/lon
        if "latitude" in row:
            row["latitude"] = b_info["median_latitude"]
        if "longitude" in row:
            row["longitude"] = b_info["median_longitude"]

        # Overlay user-provided fields
        for k, v in user_payload.items():
            if k in row and v is not None:
                row[k] = v

        return pd.DataFrame([row], columns=self.raw_input_columns)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run end-to-end Stage E prediction on a raw DataFrame."""
        X_ordered = df[self.raw_input_columns].copy()
        X_mat = self.bundle["preprocessor"].transform(X_ordered)
        if not np.isfinite(X_mat).all():
            raise ValueError("Non-finite features produced during preprocessing.")

        min_gbp = float(self.bundle["min_price_gbp"])
        weights = self.bundle["ensemble_config"]["weights_log_space"]
        alpha_cal = float(self.bundle["ensemble_config"]["calib_alpha_full_oof"])
        q80 = float(self.bundle["conformal_config"]["q_log_80"])
        q90 = float(self.bundle["conformal_config"]["q_log_90"])

        z_blend = np.zeros(len(X_ordered), dtype=np.float64)
        member_gbp: dict[str, np.ndarray] = {}

        for m_name, w in weights.items():
            z_m = np.asarray(self.bundle["models"][m_name].predict(X_mat), dtype=np.float64)
            member_gbp[m_name] = np.clip(_safe_expm1(z_m), min_gbp, None)
            z_blend += float(w) * z_m

        pred_median = np.clip(_safe_expm1(z_blend), min_gbp, None)
        pred_mean = np.clip(pred_median * alpha_cal, min_gbp, None)
        pi80_lo = np.clip(_safe_expm1(z_blend - q80), min_gbp, None)
        pi80_hi = _safe_expm1(z_blend + q80)
        pi90_lo = np.clip(_safe_expm1(z_blend - q90), min_gbp, None)
        pi90_hi = _safe_expm1(z_blend + q90)

        member_std = np.std(np.column_stack(list(member_gbp.values())), axis=1)

        return pd.DataFrame(
            {
                "pred_median_gbp": np.round(pred_median, 2),
                "pred_mean_gbp": np.round(pred_mean, 2),
                "pi80_lo_gbp": np.round(pi80_lo, 2),
                "pi80_hi_gbp": np.round(pi80_hi, 2),
                "pi90_lo_gbp": np.round(pi90_lo, 2),
                "pi90_hi_gbp": np.round(pi90_hi, 2),
                "pred_xgb_gbp": np.round(member_gbp["XGBoost (Tuned)"], 2),
                "pred_lgb_gbp": np.round(member_gbp["LightGBM (Tuned)"], 2),
                "pred_cat_gbp": np.round(member_gbp["CatBoost (Tuned)"], 2),
                "member_std_gbp": np.round(member_std, 2),
            },
            index=X_ordered.index,
        )

    def predict_listing(self, user_payload: dict[str, Any]) -> dict[str, Any]:
        """Enrich a single listing payload and return a JSON-ready prediction dict."""
        df = self.enrich_payload(user_payload)
        res = self.predict_dataframe(df).iloc[0].to_dict()
        res = {k: float(v) for k, v in res.items()}
        res["borough"] = user_payload["borough"]
        res["caution_note"] = (
            "Hotel room listings have higher price variance in London; treat intervals conservatively."
            if user_payload.get("room_type") == "Hotel room"
            else None
        )
        return res

    def simulate_what_if(self, user_payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Run actionable host counterfactual pricing levers on a single listing."""
        base = self.predict_listing(user_payload)
        base_price = base["pred_median_gbp"]

        levers: list[tuple[str, dict[str, Any]]] = [
            (
                "Add Air Conditioning",
                {
                    **user_payload,
                    "amenities": _append_amenities(user_payload.get("amenities"), ["Air conditioning"]),
                },
            ),
            (
                "Add Luxury Bundle (AC + Dishwasher + Gym + Balcony)",
                {
                    **user_payload,
                    "amenities": _append_amenities(
                        user_payload.get("amenities"),
                        ["Air conditioning", "Dishwasher", "Gym", "Patio or balcony", "Elevator"],
                    ),
                },
            ),
            (
                "Expand +1 Bedroom & +2 Guests",
                {
                    **user_payload,
                    "bedrooms": float(user_payload.get("bedrooms") or 1.0) + 1.0,
                    "accommodates": int(user_payload.get("accommodates", 2)) + 2,
                    "beds": float(user_payload.get("beds") or 1.0) + 1.0,
                },
            ),
        ]

        if user_payload.get("room_type") == "Private room":
            levers.append(
                (
                    "Upgrade Private Room -> Entire Home/Apt",
                    {
                        **user_payload,
                        "room_type": "Entire home/apt",
                        "property_type": "Entire rental unit",
                        "bathrooms_text": "1 bath",
                    },
                )
            )

        if int(user_payload.get("minimum_nights", 2)) >= 7:
            levers.append(
                (
                    "Relax Minimum Stay -> 2 Nights",
                    {**user_payload, "minimum_nights": 2},
                )
            )

        results = []
        for label, mod_payload in levers:
            new_pred = self.predict_listing(mod_payload)["pred_median_gbp"]
            delta_gbp = round(new_pred - base_price, 2)
            delta_pct = round(((new_pred - base_price) / base_price) * 100.0, 2)
            results.append(
                {
                    "lever": label,
                    "base_gbp": base_price,
                    "new_gbp": new_pred,
                    "delta_gbp": delta_gbp,
                    "delta_pct": delta_pct,
                }
            )
        return sorted(results, key=lambda x: x["delta_pct"], reverse=True)