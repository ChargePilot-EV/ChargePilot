"""Machine Learning energy (kWhDelivered) prediction for Caltech ACN-Data sessions."""

import json
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from acn_analytics import _to_local_datetime
from acn_ingestion import parse_acn_timestamp
from config import BASE_DIR, Config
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
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_indices),
        ]
    )


def _candidate_estimators() -> List[Tuple[str, Any]]:
    return [
        ("DummyRegressor", DummyRegressor(strategy="mean")),
        ("LinearRegression", LinearRegression()),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=80, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
            ),
        ),
        (
            "ExtraTreesRegressor",
            ExtraTreesRegressor(
                n_estimators=80, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
            ),
        ),
        (
            "GradientBoostingRegressor",
            GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42
            ),
        ),
        (
            "HistGradientBoostingRegressor",
            HistGradientBoostingRegressor(
                max_iter=120, max_depth=5, learning_rate=0.08, random_state=42
            ),
        ),
    ]


def _evaluate_models(
    train_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    include_user_id: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Pipeline]]:
    """Train and evaluate all candidate regression algorithms on a train/test split."""
    X_train, y_train = _records_to_matrix(train_records, include_user_id=include_user_id)
    X_test, y_test = _records_to_matrix(test_records, include_user_id=include_user_id)

    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}

    for name, estimator in _candidate_estimators():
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


def extract_user_input_ml_dataset(json_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Extract start-of-session features plus driver userInputs[0] (kWhRequested, milesRequested,
    minutesAvailable) from an official ACN-Data JSON export.
    Guards against target leakage by requiring userInputs[0].modifiedAt <= doneChargingTime.
    """
    target_path = json_path or os.path.join(BASE_DIR, "data", "acndata_sessions.json")
    if not os.path.exists(target_path):
        return []
    with open(target_path, mode="r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw.get("_items", raw) if isinstance(raw, dict) else raw

    records: List[Dict[str, Any]] = []
    for it in items:
        conn_dt = parse_acn_timestamp(it.get("connectionTime"))
        kwh = it.get("kWhDelivered")
        if conn_dt is None or kwh is None:
            continue
        done_dt = parse_acn_timestamp(it.get("doneChargingTime"))
        ldt = _to_local_datetime(conn_dt, it.get("timezone"))
        wd = ldt.weekday()
        kwh_req = miles_req = min_avail = float("nan")
        ui = it.get("userInputs")
        if ui and isinstance(ui, list) and len(ui) > 0:
            u0 = ui[0]
            mod0 = parse_acn_timestamp(u0.get("modifiedAt"))
            if done_dt is None or mod0 is None or mod0 <= done_dt:
                if u0.get("kWhRequested") is not None:
                    kwh_req = float(u0["kWhRequested"])
                if u0.get("milesRequested") is not None:
                    miles_req = float(u0["milesRequested"])
                if u0.get("minutesAvailable") is not None:
                    min_avail = float(u0["minutesAvailable"])

        uid = str(it.get("userID")).strip() if it.get("userID") is not None else "UNKNOWN"
        records.append(
            {
                "connection_time": conn_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "connection_hour": ldt.hour,
                "day_of_week": wd,
                "is_weekend": 1 if wd >= 5 else 0,
                "month": ldt.month,
                "kwh_requested": kwh_req,
                "miles_requested": miles_req,
                "minutes_available": min_avail,
                "station_id": str(it.get("stationID") or "UNKNOWN").strip(),
                "user_id": uid,
                "kwh_delivered": float(kwh),
            }
        )
    records.sort(key=lambda r: r["connection_time"])
    return records


def _build_user_input_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                [0, 1, 2, 3, 4, 5, 6],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [7]),
        ]
    )


def _records_to_ui_matrix(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    X = np.array(
        [
            [
                r["connection_hour"],
                r["day_of_week"],
                r["is_weekend"],
                r["month"],
                r["kwh_requested"],
                r["miles_requested"],
                r["minutes_available"],
                r["station_id"],
            ]
            for r in records
        ],
        dtype=object,
    )
    y = np.array([r["kwh_delivered"] for r in records], dtype=float)
    return X, y


def evaluate_user_input_models(json_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Evaluate leakage-guarded userInputs models (without user_id) on chronological
    and user-grouped 80/20 splits.
    """
    records = extract_user_input_ml_dataset(json_path=json_path)
    if len(records) < 20:
        return None

    train_recs, test_recs = chronological_split(records, train_ratio=0.80)
    X_tr, y_tr = _records_to_ui_matrix(train_recs)
    X_te, y_te = _records_to_ui_matrix(test_recs)

    chrono_results: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}
    for name, est in _candidate_estimators():
        pipe = Pipeline([("preprocess", _build_user_input_preprocessor()), ("model", est)])
        pipe.fit(X_tr, y_tr)
        preds = np.maximum(0.0, pipe.predict(X_te))
        chrono_results.append(
            {
                "model": name,
                "include_user_id": False,
                "include_user_inputs": True,
                "mae": round(float(mean_absolute_error(y_te, preds)), 4),
                "rmse": round(float(math.sqrt(mean_squared_error(y_te, preds))), 4),
                "r2": round(float(r2_score(y_te, preds)), 4),
            }
        )
        fitted_pipes[name] = pipe

    best_chrono = min(chrono_results, key=lambda r: r["mae"])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    g_tr_idx, g_te_idx = next(gss.split(records, groups=[r["user_id"] for r in records]))
    X_g_tr, y_g_tr = _records_to_ui_matrix([records[i] for i in g_tr_idx])
    X_g_te, y_g_te = _records_to_ui_matrix([records[i] for i in g_te_idx])

    grouped_results: List[Dict[str, Any]] = []
    for name, est in _candidate_estimators():
        pipe = Pipeline([("preprocess", _build_user_input_preprocessor()), ("model", est)])
        pipe.fit(X_g_tr, y_g_tr)
        preds = np.maximum(0.0, pipe.predict(X_g_te))
        grouped_results.append(
            {
                "model": name,
                "include_user_id": False,
                "include_user_inputs": True,
                "mae": round(float(mean_absolute_error(y_g_te, preds)), 4),
                "rmse": round(float(math.sqrt(mean_squared_error(y_g_te, preds))), 4),
                "r2": round(float(r2_score(y_g_te, preds)), 4),
            }
        )
    best_grouped = min(grouped_results, key=lambda r: r["mae"])

    return {
        "total_sessions": len(records),
        "sessions_with_user_inputs": sum(1 for r in records if not math.isnan(r["kwh_requested"])),
        "best_chronological": best_chrono,
        "best_user_grouped": best_grouped,
        "chronological_models": chrono_results,
        "user_grouped_models": grouped_results,
        "best_pipeline": fitted_pipes[best_chrono["model"]],
    }


def train_and_evaluate_kwh_models(
    db_path: Optional[str] = None,
    model_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
    acn_json_path: Optional[str] = None,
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

    returning_pipe = pipes_with_user[best_with_user["model"]]
    generalization_pipe = pipes_no_user[best_no_user["model"]]

    if best_with_user["mae"] <= best_no_user["mae"]:
        best_entry = best_with_user
    else:
        best_entry = best_no_user

    train_users = {r["user_id"] for r in train_records}
    train_stations = {r["station_id"] for r in train_records}
    unseen_test_users = sum(1 for r in test_records if r["user_id"] not in train_users)

    # Disaggregated known-user (returning_pipe) vs unseen-user (generalization_pipe) holdout metrics
    X_test_ret, y_test_all = _records_to_matrix(test_records, include_user_id=True)
    X_test_gen, _ = _records_to_matrix(test_records, include_user_id=False)
    preds_ret = [max(0.0, float(p)) for p in returning_pipe.predict(X_test_ret)]
    preds_gen = [max(0.0, float(p)) for p in generalization_pipe.predict(X_test_gen)]

    known_idx = [i for i, r in enumerate(test_records) if r["user_id"] in train_users]
    unseen_idx = [i for i, r in enumerate(test_records) if r["user_id"] not in train_users]

    def _subset_metrics(indices: List[int], pred_vec: List[float]) -> Dict[str, Any]:
        if len(indices) < 2:
            return {"count": len(indices), "mae": None, "rmse": None, "r2": None}
        yt = [y_test_all[i] for i in indices]
        yp = [pred_vec[i] for i in indices]
        return {
            "count": len(indices),
            "mae": round(float(mean_absolute_error(yt, yp)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(yt, yp))), 4),
            "r2": round(float(r2_score(yt, yp)), 4),
        }

    # User-grouped split honesty benchmark (zero user overlap between train & test)
    unique_user_groups = {r["user_id"] for r in records}
    user_grouped_split: Dict[str, Any] = {"count": 0, "mae": None, "rmse": None, "r2": None}
    user_grouped_models: List[Dict[str, Any]] = []
    if len(unique_user_groups) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        g_tr_idx, g_te_idx = next(gss.split(records, groups=[r["user_id"] for r in records]))
        g_tr = [records[i] for i in g_tr_idx]
        g_te = [records[i] for i in g_te_idx]
        user_grouped_models, _ = _evaluate_models(g_tr, g_te, include_user_id=False)
        best_grouped = min(user_grouped_models, key=lambda r: r["mae"])
        user_grouped_split = {
            "count": len(g_te),
            "model": best_grouped["model"],
            "mae": best_grouped["mae"],
            "rmse": best_grouped["rmse"],
            "r2": best_grouped["r2"],
        }

    target_model_path = model_path or Config.KWH_MODEL_PATH
    target_metrics_path = metrics_path or Config.KWH_METRICS_PATH
    os.makedirs(os.path.dirname(target_model_path), exist_ok=True)
    os.makedirs(os.path.dirname(target_metrics_path), exist_ok=True)

    ui_eval = None
    if acn_json_path is not None or db_path is None:
        ui_eval = evaluate_user_input_models(json_path=acn_json_path)

    artifact = {
        "pipeline": generalization_pipe,
        "generalization_pipeline": generalization_pipe,
        "generalization_model_name": best_no_user["model"],
        "generalization_metrics": best_no_user,
        "returning_user_pipeline": returning_pipe,
        "returning_user_model_name": best_with_user["model"],
        "returning_user_metrics": best_with_user,
        "model_name": best_no_user["model"],
        "include_user_id": False,
        "known_users": sorted(train_users - {"UNKNOWN"}),
        "known_stations": sorted(train_stations),
        "feature_columns": NUMERIC_FEATURES + ["station_id"],
    }
    if ui_eval is not None:
        artifact["request_aware_pipeline"] = ui_eval["best_pipeline"]
        artifact["request_aware_model_name"] = ui_eval["best_chronological"]["model"]
        artifact["request_aware_metrics"] = ui_eval["best_chronological"]
        artifact["request_aware_grouped_metrics"] = ui_eval["best_user_grouped"]

    joblib.dump(artifact, target_model_path)
    clear_kwh_model_cache()

    summary = {
        "trained_at": utc_now_iso(),
        "total_real_sessions": len(records),
        "train_sessions": len(train_records),
        "test_sessions": len(test_records),
        "train_date_range": f"{train_records[0]['connection_time']} -> {train_records[-1]['connection_time']}",
        "test_date_range": f"{test_records[0]['connection_time']} -> {test_records[-1]['connection_time']}",
        "unseen_test_user_sessions": unseen_test_users,
        "best_model": best_entry,
        "generalization_model": best_no_user,
        "returning_user_model": best_with_user,
        "known_user_metrics": _subset_metrics(known_idx, preds_ret),
        "unseen_user_metrics": _subset_metrics(unseen_idx, preds_gen),
        "user_grouped_split": user_grouped_split,
        "user_grouped_models": user_grouped_models,
        "user_id_ablation": {
            "best_with_user_id": best_with_user,
            "best_without_user_id": best_no_user,
            "user_id_improved_mae": best_with_user["mae"] < best_no_user["mae"],
            "mae_delta": round(best_no_user["mae"] - best_with_user["mae"], 4),
        },
        "models_with_user_id": res_with_user,
        "models_without_user_id": res_no_user,
    }
    if ui_eval is not None:
        summary["user_inputs_evaluation"] = {
            k: v for k, v in ui_eval.items() if k != "best_pipeline"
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
    kwh_requested: Optional[float] = None,
    miles_requested: Optional[float] = None,
    minutes_available: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Predict expected kWhDelivered at session start using the saved best regression pipeline.
    Safely handles unseen stations/users and missing/null user_id.
    """
    path = model_path or Config.KWH_MODEL_PATH
    artifact = _load_kwh_artifact(path)

    hour = max(0, min(23, int(connection_hour)))
    dow = max(0, min(6, int(day_of_week)))
    mo = max(1, min(12, int(month)))
    is_wknd = 1 if dow >= 5 else 0
    clean_station = str(station_id or "").strip() or "UNKNOWN"
    clean_user = str(user_id).strip() if user_id is not None and str(user_id).strip() != "" else "UNKNOWN"

    known_users_set = set(artifact.get("known_users") or [])
    known_stations_set = set(artifact.get("known_stations") or [])
    if clean_user == "UNKNOWN":
        user_status = "anonymous_unknown"
    elif known_users_set and clean_user in known_users_set:
        user_status = "known_user"
    else:
        user_status = "unseen_user"

    station_status = (
        "known_station"
        if (not known_stations_set or clean_station in known_stations_set)
        else "unseen_station"
    )

    gen_pipe: Optional[Pipeline] = artifact.get("generalization_pipeline")
    ret_pipe: Optional[Pipeline] = artifact.get("returning_user_pipeline")
    req_pipe: Optional[Pipeline] = artifact.get("request_aware_pipeline")

    has_request_inputs = any(
        val is not None for val in (kwh_requested, miles_requested, minutes_available)
    )

    if has_request_inputs and req_pipe is not None:
        pipe = req_pipe
        model_name = artifact.get("request_aware_model_name", "HistGradientBoostingRegressor")
        model_tier = "request_aware"
        include_user = False
        row_arr = np.array(
            [
                [
                    hour,
                    dow,
                    is_wknd,
                    mo,
                    float(kwh_requested) if kwh_requested is not None else float("nan"),
                    float(miles_requested) if miles_requested is not None else float("nan"),
                    float(minutes_available) if minutes_available is not None else float("nan"),
                    clean_station,
                ]
            ],
            dtype=object,
        )
        req_metrics = artifact.get("request_aware_metrics") or {}
        req_grp = artifact.get("request_aware_grouped_metrics") or {}
        reliability_summary = (
            f"Request-aware generalization model ({model_name}, chronological R2={req_metrics.get('r2')}, "
            f"user-grouped R2={req_grp.get('r2')}) using session-start userInputs."
        )
        pred = max(0.0, float(pipe.predict(row_arr)[0]))
    elif user_status == "known_user" and ret_pipe is not None:
        pipe = ret_pipe
        model_name = artifact.get("returning_user_model_name", artifact["model_name"])
        model_tier = "returning_user"
        include_user = True
        row = [hour, dow, is_wknd, mo, clean_station, clean_user]
        ret_metrics = artifact.get("returning_user_metrics") or {}
        reliability_summary = (
            f"Returning-user model ({model_name}, chronological holdout MAE={ret_metrics.get('mae')}, R2={ret_metrics.get('r2')})."
            if ret_metrics
            else f"Returning-user model ({model_name})."
        )
        pred = max(0.0, float(pipe.predict([row])[0]))
    elif gen_pipe is not None:
        pipe = gen_pipe
        model_name = artifact.get("generalization_model_name", artifact["model_name"])
        model_tier = "generalization"
        include_user = False
        row = [hour, dow, is_wknd, mo, clean_station]
        gen_metrics = artifact.get("generalization_metrics") or {}
        reliability_summary = (
            f"Generalization model without user_id memorization ({model_name}, holdout MAE={gen_metrics.get('mae')}, R2={gen_metrics.get('r2')})."
            if gen_metrics
            else f"Generalization model without user_id memorization ({model_name})."
        )
        pred = max(0.0, float(pipe.predict([row])[0]))
    else:
        pipe = artifact["pipeline"]
        model_name = artifact["model_name"]
        include_user = bool(artifact.get("include_user_id", True))
        model_tier = "returning_user" if include_user else "generalization"
        row = [hour, dow, is_wknd, mo, clean_station]
        if include_user:
            row.append(clean_user)
        reliability_summary = f"Model ({model_name})."
        pred = max(0.0, float(pipe.predict([row])[0]))

    used_unknown_fallback = user_status != "known_user" and model_tier != "request_aware"
    station_note = (
        " Unseen station ID: relying on temporal features only."
        if station_status == "unseen_station"
        else ""
    )
    if model_tier == "request_aware":
        note = (
            "Request-aware prediction: uses driver-submitted plug-in request fields (kWhRequested / milesRequested / minutesAvailable) "
            "without user_id memorization. Statistical estimate only." + station_note
        )
    elif user_status == "known_user":
        note = (
            "Known returning user: prediction uses historical user, station, and temporal patterns. "
            "Statistical estimate only — not a guaranteed charging requirement." + station_note
        )
    elif user_status == "unseen_user":
        note = (
            "Unseen user fallback: routed to the generalization model (no user_id memorization), "
            "relying on station and temporal patterns only (unseen-user R2 is near zero). "
            "Statistical estimate only — not a guaranteed charging requirement." + station_note
        )
    else:
        note = (
            "Anonymous/unknown user fallback: routed to the generalization model (no user_id memorization), "
            "relying on station and temporal patterns only. Statistical estimate only — not a guaranteed charging requirement."
            + station_note
        )
    return {
        "predicted_kwh": round(pred, 2),
        "model_name": model_name,
        "model_tier": model_tier,
        "include_user_id": include_user,
        "user_status": user_status,
        "station_status": station_status,
        "used_unknown_user_fallback": used_unknown_fallback,
        "reliability_summary": reliability_summary,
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
