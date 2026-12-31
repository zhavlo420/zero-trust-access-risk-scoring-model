from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.model import ProjectModel


CHECKPOINT = os.getenv("MODEL_CHECKPOINT", "artifacts/checkpoint.joblib")
model: ProjectModel | None = None


class PredictionRequest(BaseModel):
    text: str | None = Field(default=None, max_length=10000)
    features: dict[str, float] | None = None

    @model_validator(mode="after")
    def require_input(self) -> "PredictionRequest":
        if self.text is None and self.features is None:
            raise ValueError("text or features is required")
        return self


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        model = ProjectModel.load(CHECKPOINT)
    except FileNotFoundError:
        model = None
    yield


app = FastAPI(title="ML Project API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ready" if model is not None else "model_unavailable"}


@app.post("/predict")
async def predict(request: PredictionRequest) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="model is not available")
    try:
        if model.family == "text":
            if not request.text or not request.text.strip():
                raise HTTPException(status_code=422, detail="text is required")
            value: Any = [request.text]
        else:
            if not request.features:
                raise HTTPException(status_code=422, detail="features are required")
            values = [request.features.get(f"feature_{i}", 0.0) for i in range(4)]
            value = np.asarray([values], dtype=np.float64)
        prediction = await asyncio.wait_for(
            asyncio.to_thread(model.predict, value),
            timeout=2.0,
        )
        return {"predicted_class": int(prediction[0]), "model_status": "ok"}
    except asyncio.TimeoutError:
        return {"predicted_class": 0, "model_status": "timeout_fallback"}
