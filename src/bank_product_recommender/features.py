from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PRODUCT_COLS


RAW_REQUIRED_COLUMNS = [
    "fecha_dato",
    "ncodpers",
    "ind_empleado",
    "pais_residencia",
    "sexo",
    "age",
    "fecha_alta",
    "ind_nuevo",
    "antiguedad",
    "indrel",
    "ult_fec_cli_1t",
    "indrel_1mes",
    "tiprel_1mes",
    "indresi",
    "indext",
    "conyuemp",
    "canal_entrada",
    "indfall",
    "tipodom",
    "cod_prov",
    "nomprov",
    "ind_actividad_cliente",
    "renta",
    "segmento",
    *PRODUCT_COLS,
]


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing raw columns so the inference path is tolerant to partial JSON payloads."""
    result = df.copy()
    for col in RAW_REQUIRED_COLUMNS:
        if col not in result.columns:
            result[col] = np.nan
    return result[RAW_REQUIRED_COLUMNS]


def clean_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a monthly customer snapshot without using future labels.

    The function is intentionally conservative: it is reused in notebooks, training code
    and the API so that offline and online transformations match.
    """
    result = ensure_columns(df)

    for col in CATEGORICAL_FEATURES:
        if col in result.columns:
            s = result[col].astype("object")
            result[col] = s.where(s.isna(), s.astype(str).str.strip())
            result[col] = result[col].mask(result[col].isin(["", "NA", "nan"]), np.nan)

    numeric_raw = [
        "age",
        "antiguedad",
        "renta",
        "cod_prov",
        "ind_nuevo",
        "indrel",
        "tipodom",
        "ind_actividad_cliente",
    ]
    for col in numeric_raw:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("float32")

    for col in PRODUCT_COLS:
        result[col] = (
            pd.to_numeric(result[col], errors="coerce")
            .fillna(0)
            .clip(0, 1)
            .astype("int8")
        )

    result["fecha_dato"] = pd.to_datetime(result["fecha_dato"], errors="coerce")
    result["fecha_alta"] = pd.to_datetime(result["fecha_alta"], errors="coerce")
    result["ult_fec_cli_1t"] = pd.to_datetime(result["ult_fec_cli_1t"], errors="coerce")

    result["age"] = result["age"].where(result["age"].between(0, 110), np.nan).astype("float32")
    result["antiguedad"] = (
        result["antiguedad"].where(result["antiguedad"].between(0, 300), np.nan).astype("float32")
    )
    if result["renta"].notna().any():
        cap = result["renta"].quantile(0.995)
        result["renta"] = result["renta"].where(result["renta"].between(0, cap), np.nan).astype("float32")

    result["month"] = result["fecha_dato"].dt.month.fillna(0).astype("int8")
    result["year"] = result["fecha_dato"].dt.year.fillna(0).astype("int16")
    result["customer_tenure_days"] = (result["fecha_dato"] - result["fecha_alta"]).dt.days.astype("float32")
    result["current_product_count"] = result[PRODUCT_COLS].sum(axis=1).astype("int8")
    result["has_any_deposit"] = result[["ind_deco_fin_ult1", "ind_deme_fin_ult1", "ind_dela_fin_ult1"]].max(axis=1).astype("int8")
    result["has_any_loan"] = result[["ind_hip_fin_ult1", "ind_pres_fin_ult1", "ind_tjcr_fin_ult1"]].max(axis=1).astype("int8")
    result["has_investment"] = result[["ind_fond_fin_ult1", "ind_valo_fin_ult1", "ind_plan_fin_ult1"]].max(axis=1).astype("int8")

    return result


def build_candidate_frame(snapshot: pd.DataFrame, product_cols: list[str] | None = None) -> pd.DataFrame:
    """Create client-product candidates for products the client does not own yet."""
    products = product_cols or PRODUCT_COLS
    snapshot = clean_snapshot(snapshot)
    rows: list[pd.DataFrame] = []

    for _, row in snapshot.iterrows():
        owned_values = np.nan_to_num(row[products].to_numpy(dtype=float), nan=0.0).astype(int)
        owned = dict(zip(products, owned_values, strict=False))
        candidates = [p for p in products if owned[p] == 0]
        if not candidates:
            continue
        repeated = pd.DataFrame([row.to_dict()] * len(candidates))
        repeated["candidate_product"] = candidates
        rows.append(repeated)

    if not rows:
        return pd.DataFrame(columns=[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *products, "candidate_product", "ncodpers"])

    return pd.concat(rows, ignore_index=True)
