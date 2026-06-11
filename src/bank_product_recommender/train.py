from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    import mlflow
except Exception:  # pragma: no cover - mlflow is optional for local smoke tests
    mlflow = None

from .config import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PRODUCT_COLS,
    PRODUCT_DESCRIPTIONS,
    RANDOM_STATE,
)
from .features import clean_snapshot
from .metrics import apk, precision_at_k, recall_at_k


def read_month_from_zip(data_path: Path, month: str, chunksize: int = 300_000) -> pd.DataFrame:
    """Stream the original 2.3GB CSV and keep only one month."""
    dtype_map = {"ncodpers": "int32"}
    dtype_map.update({col: "float32" for col in PRODUCT_COLS})

    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(data_path, compression="zip", dtype=dtype_map, chunksize=chunksize, low_memory=False):
        part = chunk[chunk["fecha_dato"].eq(month)]
        if not part.empty:
            parts.append(part.copy())

    if not parts:
        raise ValueError(f"Month {month} was not found in {data_path}")

    return clean_snapshot(pd.concat(parts, ignore_index=True))


def make_candidate_dataset(
    curr: pd.DataFrame,
    nxt: pd.DataFrame,
    neg_ratio: int = 8,
    max_negatives: int = 250_000,
    random_state: int = RANDOM_STATE,
    transition_name: str = "",
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    curr_idx = curr.set_index("ncodpers", drop=False)
    nxt_prod = nxt.set_index("ncodpers")[PRODUCT_COLS]
    common = curr_idx.index.intersection(nxt_prod.index)

    curr_common = curr_idx.loc[common]
    cprod = curr_common[PRODUCT_COLS].to_numpy(dtype=np.int8)
    nprod = nxt_prod.loc[common].to_numpy(dtype=np.int8)

    new_mask = nprod > cprod
    available_mask = cprod == 0

    pos_rows, pos_products = np.where(new_mask)
    n_pos = len(pos_rows)
    desired_neg = min(max_negatives, n_pos * neg_ratio)

    neg_rows_parts: list[np.ndarray] = []
    neg_product_parts: list[np.ndarray] = []
    collected = 0

    while collected < desired_neg:
        draw = int((desired_neg - collected) * 1.8) + 1000
        rows = rng.integers(0, len(common), size=draw)
        products = rng.integers(0, len(PRODUCT_COLS), size=draw)
        ok = available_mask[rows, products] & (~new_mask[rows, products])
        rows = rows[ok]
        products = products[ok]
        take = min(len(rows), desired_neg - collected)
        if take > 0:
            neg_rows_parts.append(rows[:take])
            neg_product_parts.append(products[:take])
            collected += take

    neg_rows = np.concatenate(neg_rows_parts)
    neg_products = np.concatenate(neg_product_parts)

    row_idx = np.concatenate([pos_rows, neg_rows])
    product_idx = np.concatenate([pos_products, neg_products])
    target = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(len(neg_rows), dtype=np.int8)])

    base = curr_common.iloc[row_idx][NUMERIC_FEATURES + CATEGORICAL_FEATURES + PRODUCT_COLS + ["ncodpers"]].reset_index(drop=True)
    base["candidate_product"] = np.array(PRODUCT_COLS, dtype=object)[product_idx]
    base["target"] = target
    base["transition"] = transition_name

    permutation = rng.permutation(len(base))
    return base.iloc[permutation].reset_index(drop=True)


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES + PRODUCT_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True, min_frequency=20)),
                    ]
                ),
                CATEGORICAL_FEATURES + ["candidate_product"],
            ),
        ],
        remainder="drop",
        sparse_threshold=0.7,
    )


def build_validation_candidates(curr: pd.DataFrame, nxt: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, list[str]], int]:
    curr_idx = curr.set_index("ncodpers", drop=False)
    nxt_prod = nxt.set_index("ncodpers")[PRODUCT_COLS]
    common = curr_idx.index.intersection(nxt_prod.index)

    curr_common = curr_idx.loc[common]
    cprod = curr_common[PRODUCT_COLS].to_numpy(dtype=np.int8)
    nprod = nxt_prod.loc[common].to_numpy(dtype=np.int8)

    new_mask = nprod > cprod
    positive_positions = np.where(new_mask.any(axis=1))[0]
    curr_positive = curr_common.iloc[positive_positions]

    rows_parts: list[np.ndarray] = []
    product_parts: list[np.ndarray] = []
    actuals: dict[int, list[str]] = {}

    for local_row, (uid, owned, new) in enumerate(
        zip(curr_positive["ncodpers"].to_numpy(), cprod[positive_positions], new_mask[positive_positions], strict=False)
    ):
        available = np.where(owned == 0)[0]
        rows_parts.append(np.full(len(available), local_row, dtype=np.int32))
        product_parts.append(available.astype(np.int8))
        actuals[int(uid)] = [PRODUCT_COLS[j] for j in np.where(new)[0]]

    row_idx = np.concatenate(rows_parts)
    product_idx = np.concatenate(product_parts)
    candidates = curr_positive.iloc[row_idx][NUMERIC_FEATURES + CATEGORICAL_FEATURES + PRODUCT_COLS + ["ncodpers"]].reset_index(drop=True)
    candidates["candidate_product"] = np.array(PRODUCT_COLS, dtype=object)[product_idx]

    return candidates, actuals, len(common)


def evaluate(model: Pipeline, curr: pd.DataFrame, nxt: pd.DataFrame, k: int = 7) -> dict[str, float]:
    candidates, actuals, total_users = build_validation_candidates(curr, nxt)
    scores = model.predict_proba(candidates[MODEL_FEATURES])[:, 1]

    pred_df = pd.DataFrame(
        {
            "ncodpers": candidates["ncodpers"].to_numpy(dtype=np.int32),
            "candidate_product": candidates["candidate_product"].to_numpy(),
            "score": scores,
        }
    )
    pred_df.sort_values(["ncodpers", "score"], ascending=[True, False], inplace=True)
    top = pred_df.groupby("ncodpers")["candidate_product"].apply(lambda s: list(s.head(k)))

    ap_scores: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []

    for uid, actual in actuals.items():
        predicted = top.get(uid, [])
        ap_scores.append(apk(actual, predicted, k))
        recalls.append(recall_at_k(actual, predicted, k))
        precisions.append(precision_at_k(actual, predicted, k))

    return {
        f"map@{k}_positive_users": float(np.mean(ap_scores)),
        f"map@{k}_all_users": float(np.sum(ap_scores) / total_users),
        f"recall@{k}_positive_users": float(np.mean(recalls)),
        f"precision@{k}_positive_users": float(np.mean(precisions)),
        "positive_users": float(len(actuals)),
        "total_users": float(total_users),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, required=True, help="Path to train_ver2.csv.zip")
    parser.add_argument("--output-model", type=Path, default=Path("models/bank_product_recommender.joblib"))
    parser.add_argument("--months", nargs=4, default=["2016-02-28", "2016-03-28", "2016-04-28", "2016-05-28"])
    parser.add_argument("--negative-ratio", type=int, default=8)
    parser.add_argument("--max-negatives", type=int, default=250_000)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()

    snapshots = {month: read_month_from_zip(args.data_path, month) for month in args.months}

    train_a = make_candidate_dataset(
        snapshots[args.months[0]],
        snapshots[args.months[1]],
        neg_ratio=args.negative_ratio,
        max_negatives=args.max_negatives,
        random_state=RANDOM_STATE,
        transition_name=f"{args.months[0]}->{args.months[1]}",
    )
    train_b = make_candidate_dataset(
        snapshots[args.months[1]],
        snapshots[args.months[2]],
        neg_ratio=args.negative_ratio,
        max_negatives=args.max_negatives,
        random_state=RANDOM_STATE + 1,
        transition_name=f"{args.months[1]}->{args.months[2]}",
    )
    train_df = pd.concat([train_a, train_b], ignore_index=True)

    params = {
        "objective": "binary",
        "n_estimators": 160,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.80,
        "colsample_bytree": 0.90,
        "reg_lambda": 3.0,
        "random_state": RANDOM_STATE,
        "n_jobs": args.n_jobs,
        "verbosity": -1,
    }

    model = Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("model", LGBMClassifier(**params)),
        ]
    )

    run_ctx = mlflow.start_run(run_name="bank_product_recommender_lgbm") if args.mlflow and mlflow else None
    try:
        if run_ctx:
            mlflow.log_params(params)
            mlflow.log_param("negative_ratio", args.negative_ratio)
            mlflow.log_param("max_negatives", args.max_negatives)
            mlflow.log_param("months", ",".join(args.months))

        model.fit(train_df[MODEL_FEATURES], train_df["target"])
        metrics = evaluate(model, snapshots[args.months[2]], snapshots[args.months[3]], k=7)
        metrics["train_rows"] = float(len(train_df))
        metrics["elapsed_sec"] = float(time.time() - start)

        if run_ctx:
            mlflow.log_metrics(metrics)

        package = {
            "pipeline": model,
            "product_cols": PRODUCT_COLS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "model_features": MODEL_FEATURES,
            "product_descriptions": PRODUCT_DESCRIPTIONS,
            "validation_metrics": metrics,
            "model_version": "1.0.0",
            "random_state": RANDOM_STATE,
        }

        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(package, args.output_model, compress=3)

        metrics_path = args.output_model.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        if run_ctx:
            mlflow.log_artifact(str(args.output_model))
            mlflow.log_artifact(str(metrics_path))
    finally:
        if run_ctx:
            mlflow.end_run()

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
