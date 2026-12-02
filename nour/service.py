"""The shortage-risk service: validated requests, guarded prediction, health and metrics."""
from __future__ import annotations

import threading
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from nour.fallback import rule_based_risk
from nour.guards import redact


class PredictRequest(BaseModel):
    """One shortage-risk question for one item at one branch. Unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid")

    branch_id: str = Field(pattern=r"^BR-[0-9]{3}$")
    item_code: str = Field(pattern=r"^[A-Z]{2}-[0-9]{5}$")
    weeks_of_cover: float = Field(ge=0, le=52, allow_inf_nan=False)
    supplier_lead_time_days: int = Field(ge=0, le=180)
    orders_last_4w: int = Field(ge=0)
    supplier_fill_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    pharmacist_note: str = Field(default="", max_length=500)


class PredictResponse(BaseModel):
    risk: float
    band: Literal["low", "medium", "high"]
    source: Literal["model", "fallback"]
    note_redacted: str
    model_version: str


def band_for(risk: float) -> str:
    """Below 0.3 -> "low"; below 0.7 -> "medium"; otherwise "high" (so 0.3 is medium, 0.7 is high)."""
    if risk < 0.3:
        return "low"
    if risk < 0.7:
        return "medium"
    return "high"


_FEATURES = ("weeks_of_cover", "supplier_lead_time_days", "orders_last_4w", "supplier_fill_rate")


class ShortageService:
    def __init__(self, model, model_version: str, training_ranges: dict[str, tuple[float, float]]):
        """`training_ranges` maps a subset of the model's feature names to an inclusive
        (lo, hi) range. `self.log: list[dict]` accumulates one entry per `predict` call."""
        self.model = model
        self.model_version = model_version
        self.training_ranges = dict(training_ranges)
        self.log: list[dict] = []
        self._lock = threading.Lock()

    def _out_of_range(self, req: PredictRequest) -> bool:
        for name, (lo, hi) in self.training_ranges.items():
            if name in _FEATURES and not (lo <= getattr(req, name) <= hi):
                return True
        return False

    def _model_risk(self, req: PredictRequest) -> tuple[float | None, str | None]:
        """Return (risk, None) when the model answered sensibly, else (None, reason)."""
        try:
            x = np.array([[getattr(req, f) for f in _FEATURES]], dtype=float)
            value = float(np.asarray(self.model.predict_proba(x))[0, 1])
        except Exception:
            return None, "model_error"
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            return None, "invalid_output"
        return value, None

    def predict(self, req: PredictRequest) -> PredictResponse:
        """Answer with the model when it is trustworthy, otherwise with the rule-based fallback.

        The note is always redacted; only the redacted note is returned or logged.
        """
        start = time.perf_counter()
        note, _ = redact(req.pharmacist_note)

        risk, reason = None, None
        if self._out_of_range(req):
            reason = "out_of_range"
        else:
            risk, reason = self._model_risk(req)
        source = "model"
        if risk is None:
            source = "fallback"
            risk = float(rule_based_risk(req.weeks_of_cover, req.supplier_fill_rate,
                                         req.supplier_lead_time_days))

        entry = {
            "branch_id": req.branch_id, "item_code": req.item_code, "risk": risk,
            "source": source, "reason": reason, "note": note,
            "model_version": self.model_version,
            "latency_ms": (time.perf_counter() - start) * 1000.0,
        }
        with self._lock:
            self.log.append(entry)
        return PredictResponse(risk=risk, band=band_for(risk), source=source,
                               note_redacted=note, model_version=self.model_version)

    def metrics(self) -> dict:
        """{"requests", "fallbacks", "fallback_rate", "p95_latency_ms"} computed from self.log
        (zeros when the log is empty; p95 via numpy.percentile(..., 95))."""
        with self._lock:
            log = list(self.log)
        n = len(log)
        fallbacks = sum(1 for e in log if e["source"] == "fallback")
        return {
            "requests": n,
            "fallbacks": fallbacks,
            "fallback_rate": fallbacks / n if n else 0.0,
            "p95_latency_ms": float(np.percentile([e["latency_ms"] for e in log], 95)) if n else 0.0,
        }


def create_app(service: ShortageService) -> FastAPI:
    """POST /predict, GET /health -> {"status": "ok", "model_version": ...}, GET /metrics.
    No endpoint may return a traceback."""
    app = FastAPI(title="Nour shortage service")

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 echoes the offending input, which may be a raw pharmacist
        # note; keep the location and message but never the submitted value.
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        return service.predict(req)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": service.model_version}

    @app.get("/metrics")
    def metrics() -> dict:
        return service.metrics()

    return app