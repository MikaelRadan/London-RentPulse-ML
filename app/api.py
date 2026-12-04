from __future__ import annotations

import json
import site
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))


def _ensure_libgomp() -> None:
    if sys.platform != "linux":
        return
    target = Path("/tmp/libgomp.so.1")
    if target.exists() or target.is_symlink():
        return
    for sp in site.getsitepackages():
        sp_path = Path(sp)
        matches = sorted(sp_path.glob("*.libs/libgomp*.so*")) or sorted(
            sp_path.rglob("libgomp*.so*")
        )
        if matches:
            try:
                target.symlink_to(matches[0])
            except FileExistsError:
                pass
            return


_ensure_libgomp()

from src.inference import ROOT_DIR, RentPulseEngine
STATIC_DIR = ROOT_DIR / "app" / "static"
ASSETS_DIR = ROOT_DIR / "assets"
ANALYTICS_PATH = ROOT_DIR / "models" / "dashboard_analytics.json"

app = FastAPI(
    title="London RentPulse ML API",
    description="Production 3-Engine GBDT Ensemble with Multiplicative Conformal Prediction Intervals (80% & 90%)",
    version="1.0.0",
)

engine = RentPulseEngine()

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_analytics() -> dict:
    if not ANALYTICS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="dashboard_analytics.json not built yet. Run: python src/build_dashboard_data.py",
        )
    return json.loads(ANALYTICS_PATH.read_text(encoding="utf-8"))


class ListingRequest(BaseModel):
    borough: str = Field(..., examples=["Camden"])
    room_type: Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"] = Field(
        default="Entire home/apt"
    )
    property_type: str = Field(default="Entire rental unit")
    accommodates: int = Field(default=2, ge=1, le=16)
    bedrooms: float | None = Field(default=1.0, ge=0, le=15)
    beds: float | None = Field(default=1.0, ge=0, le=20)
    bathrooms_text: str | None = Field(default="1 bath")
    amenities: str | None = Field(
        default='["Wifi", "Kitchen", "Washer", "TV", "Dedicated workspace"]'
    )
    minimum_nights: int = Field(default=2, ge=1, le=365)
    maximum_nights: int = Field(default=180, ge=1, le=1125)
    latitude: float | None = Field(default=None, ge=51.25, le=51.72)
    longitude: float | None = Field(default=None, ge=-0.55, le=0.35)


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "London RentPulse ML API is live. Visit /docs or build app/static/index.html."}


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model_stage": engine.bundle["stage"],
        "n_features": engine.bundle["n_features_out"],
        "n_boroughs": len(engine.valid_boroughs),
    }


@app.get("/boroughs")
def list_boroughs() -> dict:
    return {
        "n_boroughs": len(engine.valid_boroughs),
        "boroughs": [
            {
                "borough": b,
                "median_latitude": engine.lookup["boroughs"][b]["median_latitude"],
                "median_longitude": engine.lookup["boroughs"][b]["median_longitude"],
            }
            for b in engine.valid_boroughs
        ],
    }


@app.get("/model-info")
def model_info() -> dict:
    return engine.model_card


@app.get("/analytics")
def get_analytics() -> dict:
    return _load_analytics()


@app.post("/predict")
def predict_price(req: ListingRequest) -> dict:
    try:
        return engine.predict_listing(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/what-if")
def what_if_simulator(req: ListingRequest) -> dict:
    try:
        payload = req.model_dump()
        return {
            "base_prediction": engine.predict_listing(payload),
            "counterfactuals": engine.simulate_what_if(payload),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc