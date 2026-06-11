from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import warnings
import numpy as np
import pandas as pd

from .config import DEFAULT_MODEL_PATH, DEFAULT_TOP_K, MODEL_FEATURES, PRODUCT_COLS, PRODUCT_DESCRIPTIONS
from .features import build_candidate_frame, clean_snapshot


class BankProductRecommender:
    """Inference wrapper for a client-product ranking model.

    The model scores every product that is not present in the current customer snapshot.
    The service returns the highest-scoring products as recommendations.
    """

    def __init__(self, model_package: dict[str, Any]):
        self.pipeline = model_package["pipeline"]
        self.product_cols = model_package.get("product_cols", PRODUCT_COLS)
        self.model_features = model_package.get("model_features", MODEL_FEATURES)
        self.product_descriptions = model_package.get("product_descriptions", PRODUCT_DESCRIPTIONS)
        self.validation_metrics = model_package.get("validation_metrics", {})
        self.model_version = model_package.get("model_version", "unknown")

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL_PATH) -> "BankProductRecommender":
        model_package = joblib.load(model_path)
        return cls(model_package)

    def _prepare_candidates(self, clients: pd.DataFrame) -> pd.DataFrame:
        snapshot = clean_snapshot(clients)
        candidates = build_candidate_frame(snapshot, self.product_cols)
        return candidates

    def predict(self, clients: pd.DataFrame | list[dict[str, Any]] | dict[str, Any], top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        if isinstance(clients, dict):
            clients_df = pd.DataFrame([clients])
        elif isinstance(clients, list):
            clients_df = pd.DataFrame(clients)
        else:
            clients_df = clients.copy()

        candidates = self._prepare_candidates(clients_df)
        if candidates.empty:
            return []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = self.pipeline.predict_proba(candidates[self.model_features])[:, 1]
        scored = pd.DataFrame(
            {
                "ncodpers": candidates["ncodpers"].to_numpy(),
                "candidate_product": candidates["candidate_product"].to_numpy(),
                "score": scores.astype(float),
            }
        )
        scored.sort_values(["ncodpers", "score"], ascending=[True, False], inplace=True)

        responses: list[dict[str, Any]] = []
        for ncodpers, group in scored.groupby("ncodpers", sort=False):
            top = group.head(top_k)
            recommendations = [
                {
                    "rank": int(rank),
                    "product": str(row.candidate_product),
                    "description": self.product_descriptions.get(str(row.candidate_product), str(row.candidate_product)),
                    "score": float(np.round(row.score, 6)),
                }
                for rank, row in enumerate(top.itertuples(index=False), start=1)
            ]
            responses.append(
                {
                    "ncodpers": None if pd.isna(ncodpers) else int(ncodpers),
                    "model_version": self.model_version,
                    "recommendations": recommendations,
                }
            )

        return responses
