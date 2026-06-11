from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    clients: list[dict[str, Any]] = Field(..., description="Monthly customer snapshots")
    top_k: int = Field(7, ge=1, le=24, description="Number of products to return")


class HealthResponse(BaseModel):
    status: str
    model_version: str
