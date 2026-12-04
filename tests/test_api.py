from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.api import app, engine

client = TestClient(app)


def test_health_and_boroughs() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["n_boroughs"] == 32

    r_boroughs = client.get("/boroughs")
    assert r_boroughs.status_code == 200
    assert len(r_boroughs.json()["boroughs"]) == 32


def test_golden_vectors_exact_parity() -> None:
    golden_path = Path(__file__).resolve().parent.parent / "models" / "golden_test_vectors.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    X_df = pd.DataFrame(
        [v["input_row"] for v in golden["vectors"]],
        columns=golden["raw_input_columns"],
    ).replace({None: np.nan})
    expected_df = pd.DataFrame(
        [v["expected_output"] for v in golden["vectors"]],
        columns=golden["expected_output_columns"],
    )

    actual_df = engine.predict_dataframe(X_df)
    for col in golden["expected_output_columns"]:
        max_diff = float(np.max(np.abs(actual_df[col].to_numpy() - expected_df[col].to_numpy())))
        assert max_diff < 0.01, f"Parity drift on {col}: £{max_diff:.6f}"


def test_predict_monotonicity_and_what_if() -> None:
    budget = client.post(
        "/predict",
        json={"borough": "Croydon", "room_type": "Private room", "accommodates": 2, "bedrooms": 1},
    ).json()
    luxury = client.post(
        "/predict",
        json={
            "borough": "Westminster",
            "room_type": "Entire home/apt",
            "accommodates": 6,
            "bedrooms": 3,
            "bathrooms_text": "2.5 baths",
        },
    ).json()

    assert budget["pred_median_gbp"] < luxury["pred_median_gbp"]
    assert budget["pi90_lo_gbp"] <= budget["pi80_lo_gbp"] <= budget["pred_median_gbp"] <= budget["pi80_hi_gbp"] <= budget["pi90_hi_gbp"]

    r_cf = client.post(
        "/what-if",
        json={"borough": "Hackney", "room_type": "Private room", "accommodates": 2, "bedrooms": 1},
    )
    assert r_cf.status_code == 200
    assert len(r_cf.json()["counterfactuals"]) >= 3