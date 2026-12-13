"""Machine Learning energy (kWhDelivered) prediction for Caltech ACN-Data sessions."""

import json
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from acn_analytics import _to_local_datetime
from acn_ingestion import parse_acn_timestamp
from config import Config
from database import get_connection, init_db, utc_now_iso

NUMERIC_FEATURES = ["connection_hour", "day_of_week", "is_weekend", "month"]
FORBIDDEN_FUTURE_COLUMNS = {
    "disconnect_time",
    "done_charging_time",
    "duration_minutes",
    "idle_minutes",
}

_KWH_MODEL_LOCK = threading.Lock()
_KWH_MODEL_CACHE: Dict[Tuple[str, float], Dict[str, Any]] = {}


def clear_kwh_model_cache() -> None:
    """Clear the process-local cached kWh predictor pipeline (used in tests or after retraining)."""
    with _KWH_MODEL_LOCK:
        _KWH_MODEL_CACHE.clear()


def _load_kwh_artifact(path: str) -> Dict[str, Any]:
    """Load kWh predictor joblib artifact once per (resolved_path, mtime) in process memory."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"kWh predictor model not found at {path}. Train models first."
        )
    abs_path = os.path.abspath(path)
    mtime = os.path.getmtime(abs_path)
    cache_key = (abs_path, mtime)
    with _KWH_MODEL_LOCK:
        cached = _KWH_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        artifact = joblib.load(abs_path)
        _KWH_MODEL_CACHE.clear()
        _KWH_MODEL_CACHE[cache_key] = artifact
        return artifact


def extract_ml_dataset(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Extract start-of-session features and kwh_delivered from ONLY real Caltech ACN-Data
    sessions (is_synthetic_sample = 0), ordered chronologically by connection_time.
    Excludes all future information (disconnect_time, done_charging_time, duration, idle).
    """
    init_db(db_path=db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT s.session_id, s.station_id, s.user_id, s.connection_time,
                   s.timezone, s.kwh_delivered
            FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = 0
            ORDER BY s.connection_time ASC
            """
        ).fetchall()
    finally:
        conn.close()

    dataset: List[Dict[str, Any]] = []
    for r in rows:
        conn_dt = parse_acn_timestamp(r["connection_time"])
        if conn_dt is None or r["kwh_delivered"] is None:
            continue
        local_dt = _to_local_datetime(conn_dt, r["timezone"])
        wd = local_dt.weekday()
        raw_uid = r["user_id"]
        uid = str(raw_uid).strip() if raw_uid is not None and str(raw_uid).strip() != "" else "UNKNOWN"

        dataset.append(
            {
                "connection_time": r["connection_time"],
                "connection_hour": local_dt.hour,
                "day_of_week": wd,
                "is_weekend": 1 if wd >= 5 else 0,
                "month": local_dt.month,
                "station_id": str(r["station_id"]).strip(),
                "user_id": uid,
                "kwh_delivered": float(r["kwh_delivered"]),
            }
        )
    return dataset


def chronological_split(
    records: List[Dict[str, Any]], train_ratio: float = 0.80
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split chronologically sorted records into first 80% train and remaining 20% test."""
    ordered = sorted(records, key=lambda x: x["connection_time"])
    split_idx = int(len(ordered) * train_ratio)
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError("Insufficient records for chronological 80/20 train/test split.")
    return ordered[:split_idx], ordered[split_idx:]


def _records_to_matrix(
    records: List[Dict[str, Any]], include_user_id: bool
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Build feature dicts and target vector, strictly excluding future/leakage keys."""
    cat_cols = ["station_id", "user_id"] if include_user_id else ["station_id"]
    allowed_cols = set(NUMERIC_FEATURES + cat_cols)
    assert not (allowed_cols & FORBIDDEN_FUTURE_COLUMNS)

    X: List[List[Any]] = []
    y: List[float] = []
    cols = NUMERIC_FEATURES + cat_cols
    for rec in records:
        X.append([rec[c] for c in cols])
        y.append(float(rec["kwh_delivered"]))
    return X, y


def build_preprocessor(include_user_id: bool = True) -> ColumnTransformer:
    """Create ColumnTransformer with StandardScaler (numeric) and OneHotEncoder (categorical)."""
    num_indices = list(range(len(NUMERIC_FEATURES)))
    cat_indices = [4, 5] if include_user_id else [4]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_indices),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_indices),
        ]
    )


def _evaluate_models(
    train_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    include_user_id: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Pipeline]]:
    """Train and evaluate all four regression algorithms on the chronological split."""
    X_train, y_train = _records_to_matrix(train_records, include_user_id=include_user_id)
    X_test, y_test = _records_to_matrix(test_records, include_user_id=include_user_id)

    candidates = [
        ("DummyRegressor", DummyRegressor(strategy="mean")),
        ("LinearRegression", LinearRegression()),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=80, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
            ),
        ),
        (
            "GradientBoostingRegressor",
            GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42
            ),
        ),
    ]

    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}

    for name, estimator in candidates:
        pipe = Pipeline(
            [
                ("preprocess", build_preprocessor(include_user_id=include_user_id)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        preds = [max(0.0, float(p)) for p in preds]

        mae = round(float(mean_absolute_error(y_test, preds)), 4)
        rmse = round(float(math.sqrt(mean_squared_error(y_test, preds))), 4)
        r2 = round(float(r2_score(y_test, preds)), 4)

        results.append(
            {
                "model": name,
                "include_user_id": include_user_id,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )
        fitted[name] = pipe

    return results, fitted


def train_and_evaluate_kwh_models(
    db_path: Optional[str] = None,
    model_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train and compare 4 regression models (with and without user_id) on chronological
    real ACN-Data sessions, save the best model by holdout MAE, and persist metrics JSON.
    """
    records = extract_ml_dataset(db_path=db_path)
    if len(records) < 20:
        raise ValueError(
            f"At least 20 real ACN sessions are required to train kWh predictor (found {len(records)})."
        )

    train_records, test_records = chronological_split(records, train_ratio=0.80)

    res_with_user, pipes_with_user = _evaluate_models(
        train_records, test_records, include_user_id=True
    )
    res_no_user, pipes_no_user = _evaluate_models(
        train_records, test_records, include_user_id=False
    )

    best_with_user = min(res_with_user, key=lambda r: r["mae"])
    best_no_user = min(res_no_user, key=lambda r: r["mae"])

    if best_with_user["mae"] <= best_no_user["mae"]:
        best_entry = best_with_user
        best_pipe = pipes_with_user[best_with_user["model"]]
    else:
        best_entry = best_no_user
        best_pipe = pipes_no_user[best_no_user["model"]]

    train_users = {r["user_id"] for r in train_records}
    unseen_test_users = sum(1 for r in test_records if r["user_id"] not in train_users)

    # Disaggregated known-user vs unseen-user holdout metrics for best model
    X_test_best, y_test_best = _records_to_matrix(
        test_records, include_user_id=best_entry["include_user_id"]
    )
    preds_best = [max(0.0, float(p)) for p in best_pipe.predict(X_test_best)]
    known_idx = [i for i, r in enumerate(test_records) if r["user_id"] in train_users]
    unseen_idx = [i for i, r in enumerate(test_records) if r["user_id"] not in train_users]

    def _subset_metrics(indices: List[int]) -> Dict[str, Any]:
        if len(indices) < 2:
            return {"count": len(indices), "mae": None, "rmse": None, "r2": None}
        yt = [y_test_best[i] for i in indices]
        yp = [preds_best[i] for i in indices]
        return {
            "count": len(indices),
            "mae": round(float(mean_absolute_error(yt, yp)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(yt, yp))), 4),
            "r2": round(float(r2_score(yt, yp)), 4),
        }

    # User-grouped split honesty benchmark (zero user overlap between train & test)
    unique_user_groups = {r["user_id"] for r in records}
    user_grouped_split: Dict[str, Any] = {"count": 0, "mae": None, "rmse": None, "r2": None}
    if len(unique_user_groups) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        g_tr_idx, g_te_idx = next(gss.split(records, groups=[r["user_id"] for r in records]))
        g_tr = [records[i] for i in g_tr_idx]
        g_te = [records[i] for i in g_te_idx]
        X_g_tr, y_g_tr = _records_to_matrix(g_tr, include_user_id=True)
        X_g_te, y_g_te = _records_to_matrix(g_te, include_user_id=True)
        g_pipe = Pipeline(
            [
                ("preprocess", build_preprocessor(include_user_id=True)),
                ("model", LinearRegression()),
            ]
        )
        g_pipe.fit(X_g_tr, y_g_tr)
        g_preds = [max(0.0, float(p)) for p in g_pipe.predict(X_g_te)]
        user_grouped_split = {
            "count": len(g_te),
            "mae": round(float(mean_absolute_error(y_g_te, g_preds)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(y_g_te, g_preds))), 4),
            "r2": round(float(r2_score(y_g_te, g_preds)), 4),
        }

    target_model_path = model_path or Config.KWH_MODEL_PATH
    target_metrics_path = metrics_path or Config.KWH_METRICS_PATH
    os.makedirs(os.path.dirname(target_model_path), exist_ok=True)
    os.makedirs(os.path.dirname(target_metrics_path), exist_ok=True)

    artifact = {
        "pipeline": best_pipe,
        "model_name": best_entry["model"],
        "include_user_id": best_entry["include_user_id"],
        "known_users": sorted(train_users - {"UNKNOWN"}),
        "feature_columns": NUMERIC_FEATURES
        + (["station_id", "user_id"] if best_entry["include_user_id"] else ["station_id"]),
    }
    joblib.dump(artifact, target_model_path)

    summary = {
        "trained_at": utc_now_iso(),
        "total_real_sessions": len(records),
        "train_sessions": len(train_records),
        "test_sessions": len(test_records),
        "train_date_range": f"{train_records[0]['connection_time']} -> {train_records[-1]['connection_time']}",
        "test_date_range": f"{test_records[0]['connection_time']} -> {test_records[-1]['connection_time']}",
        "unseen_test_user_sessions": unseen_test_users,
        "best_model": best_entry,
        "known_user_metrics": _subset_metrics(known_idx),
        "unseen_user_metrics": _subset_metrics(unseen_idx),
        "user_grouped_split": user_grouped_split,
        "user_id_ablation": {
            "best_with_user_id": best_with_user,
            "best_without_user_id": best_no_user,
            "user_id_improved_mae": best_with_user["mae"] < best_no_user["mae"],
            "mae_delta": round(best_no_user["mae"] - best_with_user["mae"], 4),
        },
        "models_with_user_id": res_with_user,
        "models_without_user_id": res_no_user,
    }

    with open(target_metrics_path, mode="w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def load_kwh_metrics(metrics_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load persisted kWh model comparison metrics if available."""
    path = metrics_path or Config.KWH_METRICS_PATH
    if not os.path.exists(path):
        return None
    with open(path, mode="r", encoding="utf-8") as f:
        return json.load(f)


def predict_session_kwh(
    connection_hour: int,
    day_of_week: int,
    month: int,
    station_id: str,
    user_id: Optional[str] = None,
    model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Predict expected kWhDelivered at session start using the saved best regression pipeline.
    Safely handles unseen stations/users and missing/null user_id.
    """
    path = model_path or Config.KWH_MODEL_PATH
    artifact = _load_kwh_artifact(path)
    pipe: Pipeline = artifact["pipeline"]
    include_user = bool(artifact["include_user_id"])

    hour = max(0, min(23, int(connection_hour)))
    dow = max(0, min(6, int(day_of_week)))
    mo = max(1, min(12, int(month)))
    is_wknd = 1 if dow >= 5 else 0
    clean_station = str(station_id or "").strip() or "UNKNOWN"
    clean_user = str(user_id).strip() if user_id is not None and str(user_id).strip() != "" else "UNKNOWN"

    row = [hour, dow, is_wknd, mo, clean_station]
    if include_user:
        row.append(clean_user)

    pred = max(0.0, float(pipe.predict([row])[0]))
    known_users_set = set(artifact.get("known_users") or [])
    if clean_user == "UNKNOWN":
        user_status = "anonymous_unknown"
    elif known_users_set and clean_user in known_users_set:
        user_status = "known_user"
    else:
        user_status = "unseen_user"

    used_unknown_fallback = user_status != "known_user"
    if user_status == "known_user":
        note = (
            "Known returning user: prediction uses historical user, station, and temporal patterns. "
            "Statistical estimate only — not a guaranteed charging requirement."
        )
    elif user_status == "unseen_user":
        note = (
            "Unseen user fallback: this user ID was not in the training set, so prediction relies on "
            "station and temporal patterns only (unseen-user generalization is weak; R2 < 0). "
            "Statistical estimate only — not a guaranteed charging requirement."
        )
    else:
        note = (
            "Anonymous/unknown user fallback: prediction relies on station and temporal patterns only, "
            "so accuracy is lower. Statistical estimate only — not a guaranteed charging requirement."
        )
    return {
        "predicted_kwh": round(pred, 2),
        "model_name": artifact["model_name"],
        "include_user_id": include_user,
        "user_status": user_status,
        "used_unknown_user_fallback": used_unknown_fallback,
        "confidence_note": note,
        "inputs": {
            "connection_hour": hour,
            "day_of_week": dow,
            "is_weekend": is_wknd,
            "month": mo,
            "station_id": clean_station,
            "user_id": clean_user,
        },
    }
