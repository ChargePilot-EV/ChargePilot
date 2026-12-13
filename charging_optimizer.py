"""Explainable Intelligent EV Charging Optimization Engine for ChargePilot."""

from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from acn_analytics import MAX_CACHE_ENTRIES, _cache_get, _cache_set, _to_local_datetime
from acn_ingestion import parse_acn_timestamp
from acn_ml import predict_session_kwh
from config import Config
from database import get_connection, init_db

DEFAULT_CHARGER_POWER_KW = 7.2  # Assumed Level-2 AC effective charging rate (kW)

DEFAULT_SCORING_WEIGHTS: Dict[str, float] = {
    "utilization": 0.25,
    "congestion": 0.30,
    "demand": 0.15,
    "efficiency": 0.15,
    "tariff": 0.05,
    "data_confidence": 0.10,
}

_PROFILE_CACHE: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()


def clear_optimizer_cache() -> None:
    """Clear the cached historical station-hour profile (used in tests or after imports)."""
    _PROFILE_CACHE.clear()


def _normalize_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Validate and normalize scoring weights so they sum to 1.0."""
    merged = dict(DEFAULT_SCORING_WEIGHTS)
    if weights:
        for key, val in weights.items():
            if key in merged:
                try:
                    num = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid weight for '{key}': {val}") from exc
                if num < 0:
                    raise ValueError(f"Weight for '{key}' must be non-negative.")
                merged[key] = num
    total = sum(merged.values())
    if total <= 0:
        raise ValueError("Scoring weights must sum to a positive value.")
    return {k: round(v / total, 6) for k, v in merged.items()}


def _build_historical_profile(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Aggregate historical station and hourly utilization/congestion/efficiency profiles
    from imported ACN-Data sessions (preferring real data is_synthetic_sample = 0).
    """
    init_db(db_path=db_path)
    conn = get_connection(db_path)
    try:
        real_cnt = conn.execute(
            """
            SELECT COUNT(*) FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = 0
            """
        ).fetchone()[0]
        is_synthetic_only = False
        if real_cnt > 0:
            max_imp = conn.execute(
                "SELECT MAX(id) FROM acn_dataset_imports WHERE is_synthetic_sample = 0"
            ).fetchone()[0]
            where_flag = 0
        else:
            syn_cnt = conn.execute(
                """
                SELECT COUNT(*) FROM acn_sessions s
                JOIN acn_dataset_imports i ON s.import_id = i.id
                WHERE i.is_synthetic_sample = 1
                """
            ).fetchone()[0]
            if syn_cnt == 0:
                return {
                    "has_data": False,
                    "data_basis": "no_historical_data",
                    "total_sessions": 0,
                    "stations": {},
                    "hourly_totals": {h: 0 for h in range(24)},
                    "station_hourly": {},
                    "global_avg_kwh": 8.5,
                    "max_station_sessions": 0,
                    "max_hourly_sessions": 0,
                }
            is_synthetic_only = True
            max_imp = conn.execute(
                "SELECT MAX(id) FROM acn_dataset_imports WHERE is_synthetic_sample = 1"
            ).fetchone()[0]
            where_flag = 1

        cache_key = (db_path or "__default__", where_flag, real_cnt, max_imp)
        cached = _cache_get(_PROFILE_CACHE, cache_key)
        if cached is not None:
            return cached

        rows = conn.execute(
            """
            SELECT s.station_id, s.connection_time, s.disconnect_time, s.done_charging_time,
                   s.kwh_delivered, s.timezone
            FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = ?
            """,
            (where_flag,),
        ).fetchall()
    finally:
        conn.close()

    station_agg: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "sessions": 0,
            "total_kwh": 0.0,
            "valid_idle_sessions": 0,
            "long_idle_sessions": 0,
            "total_conn_min": 0.0,
            "total_active_min": 0.0,
            "total_idle_min": 0.0,
        }
    )
    hourly_totals: Dict[int, int] = {h: 0 for h in range(24)}
    station_hourly: Dict[Tuple[str, int], Dict[str, Any]] = defaultdict(
        lambda: {"sessions": 0, "total_kwh": 0.0, "idle_sum": 0.0, "idle_cnt": 0}
    )

    total_kwh_all = 0.0
    total_sessions = 0
    for r in rows:
        conn_dt = parse_acn_timestamp(r["connection_time"])
        if conn_dt is None or r["kwh_delivered"] is None:
            continue
        local_dt = _to_local_datetime(conn_dt, r["timezone"])
        hr = local_dt.hour
        st = str(r["station_id"]).strip()
        kwh = max(0.0, float(r["kwh_delivered"]))

        total_sessions += 1
        total_kwh_all += kwh
        hourly_totals[hr] += 1

        sa = station_agg[st]
        sa["sessions"] += 1
        sa["total_kwh"] += kwh

        sh = station_hourly[(st, hr)]
        sh["sessions"] += 1
        sh["total_kwh"] += kwh

        disc_dt = parse_acn_timestamp(r["disconnect_time"])
        done_dt = parse_acn_timestamp(r["done_charging_time"])
        if disc_dt is not None and done_dt is not None:
            conn_min = (disc_dt - conn_dt).total_seconds() / 60.0
            active_min = (done_dt - conn_dt).total_seconds() / 60.0
            idle_min = (disc_dt - done_dt).total_seconds() / 60.0
            if conn_min > 0 and active_min >= 0 and idle_min >= 0:
                sa["valid_idle_sessions"] += 1
                sa["total_conn_min"] += conn_min
                sa["total_active_min"] += active_min
                sa["total_idle_min"] += idle_min
                if idle_min >= 120.0:
                    sa["long_idle_sessions"] += 1
                sh["idle_sum"] += idle_min
                sh["idle_cnt"] += 1

    if total_sessions == 0:
        return {
            "has_data": False,
            "data_basis": "no_historical_data",
            "total_sessions": 0,
            "stations": {},
            "hourly_totals": hourly_totals,
            "station_hourly": {},
            "global_avg_kwh": 8.5,
            "max_station_sessions": 0,
            "max_hourly_sessions": 0,
        }

    stations_out: Dict[str, Dict[str, Any]] = {}
    max_station_sessions = max(v["sessions"] for v in station_agg.values())
    max_hourly_sessions = max(hourly_totals.values()) if hourly_totals else 1

    for st, sa in station_agg.items():
        n = sa["sessions"]
        v_idle = sa["valid_idle_sessions"]
        active_share = (
            sa["total_active_min"] / sa["total_conn_min"]
            if sa["total_conn_min"] > 0
            else 0.65
        )
        long_idle_rate = sa["long_idle_sessions"] / v_idle if v_idle > 0 else 0.25
        avg_idle_min = sa["total_idle_min"] / v_idle if v_idle > 0 else 45.0
        stations_out[st] = {
            "station_id": st,
            "sessions": n,
            "avg_kwh": round(sa["total_kwh"] / n, 2),
            "utilization_ratio": round(n / max_station_sessions, 4) if max_station_sessions else 0.0,
            "active_share": round(max(0.0, min(1.0, active_share)), 4),
            "long_idle_rate": round(max(0.0, min(1.0, long_idle_rate)), 4),
            "avg_idle_min": round(avg_idle_min, 1),
        }

    sh_out = {
        k: {
            "sessions": v["sessions"],
            "avg_kwh": round(v["total_kwh"] / v["sessions"], 2),
            "avg_idle_min": round(v["idle_sum"] / v["idle_cnt"], 1) if v["idle_cnt"] > 0 else None,
        }
        for k, v in station_hourly.items()
    }

    profile = {
        "has_data": True,
        "data_basis": "synthetic_fallback" if is_synthetic_only else "historical_acn_data",
        "total_sessions": total_sessions,
        "stations": stations_out,
        "hourly_totals": hourly_totals,
        "station_hourly": sh_out,
        "global_avg_kwh": round(total_kwh_all / total_sessions, 2),
        "max_station_sessions": max_station_sessions,
        "max_hourly_sessions": max(1, max_hourly_sessions),
    }
    _cache_set(_PROFILE_CACHE, cache_key, profile, max_entries=MAX_CACHE_ENTRIES)
    return profile


def _congestion_label(congestion_risk: float) -> str:
    """Map normalized congestion risk [0..1] to a human-readable category."""
    if congestion_risk < 0.35:
        return "Low"
    if congestion_risk < 0.65:
        return "Moderate"
    return "High"


def _format_window(hour: int) -> str:
    """Format a 2-hour recommended charging window around the target local hour."""
    end_hour = (hour + 2) % 24
    return f"{hour:02d}:00-{end_hour:02d}:00"


def recommend_charging_plan(
    connection_hour: int = 9,
    day_of_week: int = 1,
    month: int = 1,
    station_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tariff_per_kwh: Optional[float] = None,
    assumed_power_kw: float = DEFAULT_CHARGER_POWER_KW,
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 5,
    db_path: Optional[str] = None,
    model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate deterministic, explainable EV charging station & time-window recommendations
    from historical ACN-Data patterns and the ChargePilot kWh prediction model.

    Never fabricates live charger availability or electricity tariffs.
    """
    try:
        hour_int = int(connection_hour)
        dow_int = int(day_of_week)
        month_int = int(month)
        top_k_int = int(top_k)
        power_kw = float(assumed_power_kw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid numeric parameter for charging optimization.") from exc

    if not (0 <= hour_int <= 23):
        raise ValueError("connection_hour must be between 0 and 23.")
    if not (0 <= dow_int <= 6):
        raise ValueError("day_of_week must be between 0 and 6.")
    if not (1 <= month_int <= 12):
        raise ValueError("month must be between 1 and 12.")
    if not (1 <= top_k_int <= 10):
        raise ValueError("top_k must be between 1 and 10.")
    if power_kw <= 0 or power_kw > 350.0:
        raise ValueError("assumed_power_kw must be between 0 and 350 kW.")

    valid_tariff: Optional[float] = None
    if tariff_per_kwh is not None and str(tariff_per_kwh).strip() != "":
        try:
            t_val = float(tariff_per_kwh)
        except (TypeError, ValueError) as exc:
            raise ValueError("tariff_per_kwh must be a valid non-negative number.") from exc
        if t_val < 0:
            raise ValueError("tariff_per_kwh cannot be negative.")
        if t_val > 0:
            valid_tariff = round(t_val, 4)

    norm_weights = _normalize_weights(weights)
    profile = _build_historical_profile(db_path=db_path)
    clean_station = (station_id or "").strip() or None
    clean_user = (user_id or "").strip() or None
    resolved_model_path = model_path or Config.KWH_MODEL_PATH

    stations_dict = profile["stations"]
    if not stations_dict:
        # Empty historical DB fallback
        fallback_station = clean_station or "UNSPECIFIED-STATION"
        pred_kwh = profile["global_avg_kwh"]
        model_info: Dict[str, Any] = {
            "model_tier": "fallback_prior",
            "model_name": "HistoricalPriorFallback",
            "user_status": "anonymous_unknown",
            "reliability_summary": "No historical ACN sessions in database; using prior baseline.",
        }
        try:
            if clean_station:
                pred = predict_session_kwh(
                    connection_hour=hour_int,
                    day_of_week=dow_int,
                    month=month_int,
                    station_id=clean_station,
                    user_id=clean_user,
                    model_path=resolved_model_path,
                )
                pred_kwh = pred["predicted_kwh"]
                model_info = pred
        except FileNotFoundError:
            pass

        est_duration = round((pred_kwh / power_kw) * 60.0, 1)
        est_cost = round(pred_kwh * valid_tariff, 2) if valid_tariff is not None else None
        primary = {
            "rank": 1,
            "station_id": fallback_station,
            "recommended_hour": hour_int,
            "recommended_time_window": _format_window(hour_int),
            "score": 40.0,
            "predicted_kwh": round(pred_kwh, 2),
            "estimated_duration_minutes": est_duration,
            "estimated_cost": est_cost,
            "expected_congestion_level": "Unknown (No Historical Data)",
            "historical_utilization_pct": None,
            "recommendation_confidence": 0.25,
            "model_tier": model_info.get("model_tier", "fallback_prior"),
            "score_breakdown": {
                "utilization": 0.4,
                "congestion": 0.4,
                "demand": 0.5,
                "efficiency": 0.5,
                "tariff": 0.5 if valid_tariff is not None else 0.5,
                "data_confidence": 0.1,
            },
            "explanation": (
                "No historical ACN charging sessions are loaded in SQLite. "
                "Returning a baseline fallback estimate using configured assumptions only."
            ),
        }
        return {
            "has_historical_data": False,
            "data_basis": "no_historical_data",
            "live_availability_verified": False,
            "tariff_configured": valid_tariff is not None,
            "configured_tariff_per_kwh": valid_tariff,
            "inputs": {
                "connection_hour": hour_int,
                "day_of_week": dow_int,
                "month": month_int,
                "station_id": clean_station,
                "user_id": clean_user or "UNKNOWN",
            },
            "weights_used": norm_weights,
            "assumptions": [
                f"Assumed effective charging power: {power_kw:.1f} kW (configured Level-2 AC assumption).",
                "Live EVSE availability and real-time OCPP connector status are NOT verified.",
                "Electricity tariff is not configured; cost is omitted."
                if valid_tariff is None
                else f"Estimated cost uses user-configured flat tariff ({valid_tariff:.2f}/kWh), not live utility pricing.",
            ],
            "live_disclaimer": (
                "Estimated recommendation based on historical data and configured assumptions only. "
                "Real-time charger availability and live tariffs are not connected."
            ),
            "primary_recommendation": primary,
            "alternative_stations": [],
            "candidates": [primary],
        }

    # Select candidate stations deterministically: requested station (if known) + top stations by support
    sorted_stations = sorted(
        stations_dict.values(),
        key=lambda s: (-s["sessions"], s["station_id"]),
    )
    candidate_station_ids: List[str] = [s["station_id"] for s in sorted_stations[:8]]
    if clean_station and clean_station in stations_dict and clean_station not in candidate_station_ids:
        candidate_station_ids.insert(0, clean_station)

    # Candidate hours: requested hour + lowest-traffic local hours from historical profile
    hourly_sorted = sorted(profile["hourly_totals"].items(), key=lambda kv: (kv[1], kv[0]))
    off_peak_hours = [h for h, _ in hourly_sorted[:3]]
    candidate_hours = []
    for h in [hour_int, (hour_int - 1) % 24, (hour_int + 1) % 24] + off_peak_hours:
        if h not in candidate_hours:
            candidate_hours.append(h)

    # Screen all (station, hour) pairs deterministically and score top candidates with ML predictor
    preliminary: List[Tuple[float, str, int]] = []
    for st_id in candidate_station_ids:
        st_info = stations_dict[st_id]
        for hr in candidate_hours:
            sh = profile["station_hourly"].get((st_id, hr))
            hr_load = profile["hourly_totals"].get(hr, 0) / profile["max_hourly_sessions"]
            st_util = st_info["utilization_ratio"]
            cong_risk = 0.50 * hr_load + 0.30 * st_info["long_idle_rate"] + 0.20 * st_util
            # Preliminary balance favoring lower congestion & higher active efficiency
            prelim_score = (1.0 - cong_risk) * 0.55 + st_info["active_share"] * 0.25 + (1.0 if sh else 0.4) * 0.20
            preliminary.append((prelim_score, st_id, hr))

    preliminary.sort(key=lambda item: (-item[0], item[1], item[2]))
    shortlist = preliminary[: max(top_k_int * 2, 8)]
    if clean_station and clean_station in stations_dict:
        req_pair = next((p for p in preliminary if p[1] == clean_station and p[2] == hour_int), None)
        if req_pair and req_pair not in shortlist:
            shortlist.append(req_pair)

    scored_candidates: List[Dict[str, Any]] = []
    max_global_kwh = max(25.0, profile["global_avg_kwh"] * 2.5)

    for _, st_id, hr in shortlist:
        st_info = stations_dict[st_id]
        sh = profile["station_hourly"].get((st_id, hr))

        # Predict energy demand using Phase J dual-model predictor (with graceful fallback)
        pred_kwh = sh["avg_kwh"] if sh else st_info["avg_kwh"]
        model_tier = "historical_station_mean"
        model_name = "HistoricalStationAverage"
        reliability_summary = "Estimated from historical station averages."
        try:
            pred = predict_session_kwh(
                connection_hour=hr,
                day_of_week=dow_int,
                month=month_int,
                station_id=st_id,
                user_id=clean_user,
                model_path=resolved_model_path,
            )
            pred_kwh = float(pred["predicted_kwh"])
            model_tier = pred.get("model_tier", "generalization")
            model_name = pred.get("model_name", "MLPredictor")
            reliability_summary = pred.get("reliability_summary", reliability_summary)
        except FileNotFoundError:
            pass

        hr_load = profile["hourly_totals"].get(hr, 0) / profile["max_hourly_sessions"]
        st_util = st_info["utilization_ratio"]
        congestion_risk = max(
            0.0,
            min(1.0, 0.50 * hr_load + 0.30 * st_info["long_idle_rate"] + 0.20 * st_util),
        )

        # Component scores in [0.0, 1.0] (higher = better recommendation)
        utilization_score = max(0.0, min(1.0, 1.0 - 0.55 * st_util))
        congestion_score = max(0.0, min(1.0, 1.0 - congestion_risk))
        demand_score = max(0.0, min(1.0, 1.0 - min(pred_kwh, max_global_kwh) / (max_global_kwh * 1.25)))
        efficiency_score = max(0.0, min(1.0, st_info["active_share"]))

        if valid_tariff is not None:
            est_cost = round(pred_kwh * valid_tariff, 2)
            tariff_score = max(0.0, min(1.0, 1.0 - min(est_cost / (max_global_kwh * valid_tariff), 1.0)))
        else:
            est_cost = None
            tariff_score = 0.5  # Neutral when no tariff is configured

        support_n = sh["sessions"] if sh else 0
        station_support = min(1.0, st_info["sessions"] / 150.0)
        hour_support = min(1.0, support_n / 15.0)
        tier_bonus = 0.15 if model_tier == "returning_user" else 0.0
        data_conf_score = max(0.20, min(0.95, 0.45 * station_support + 0.40 * hour_support + tier_bonus))

        weighted_score = (
            norm_weights["utilization"] * utilization_score
            + norm_weights["congestion"] * congestion_score
            + norm_weights["demand"] * demand_score
            + norm_weights["efficiency"] * efficiency_score
            + norm_weights["tariff"] * tariff_score
            + norm_weights["data_confidence"] * data_conf_score
        )
        score_100 = round(weighted_score * 100.0, 2)
        est_duration = round((pred_kwh / power_kw) * 60.0, 1)
        cong_label = _congestion_label(congestion_risk)

        explanation = (
            f"Station {st_id} at {_format_window(hr)} has {cong_label.lower()} historical congestion "
            f"(hourly load {round(hr_load * 100, 1)}%, long-idle rate {round(st_info['long_idle_rate'] * 100, 1)}%), "
            f"{round(st_info['active_share'] * 100, 1)}% active charging efficiency, and "
            f"{st_info['sessions']} historical ACN sessions."
        )

        scored_candidates.append(
            {
                "station_id": st_id,
                "recommended_hour": hr,
                "recommended_time_window": _format_window(hr),
                "score": score_100,
                "predicted_kwh": round(pred_kwh, 2),
                "estimated_duration_minutes": est_duration,
                "estimated_cost": est_cost,
                "expected_congestion_level": cong_label,
                "congestion_risk": round(congestion_risk, 4),
                "historical_utilization_pct": round(st_util * 100.0, 1),
                "historical_station_sessions": st_info["sessions"],
                "historical_hour_sessions": support_n,
                "active_efficiency_pct": round(st_info["active_share"] * 100.0, 1),
                "recommendation_confidence": round(data_conf_score, 4),
                "model_tier": model_tier,
                "model_name": model_name,
                "reliability_summary": reliability_summary,
                "score_breakdown": {
                    "utilization": round(utilization_score, 4),
                    "congestion": round(congestion_score, 4),
                    "demand": round(demand_score, 4),
                    "efficiency": round(efficiency_score, 4),
                    "tariff": round(tariff_score, 4),
                    "data_confidence": round(data_conf_score, 4),
                },
                "explanation": explanation,
            }
        )

    scored_candidates.sort(
        key=lambda c: (-c["score"], c["station_id"], c["recommended_hour"])
    )
    ranked = []
    seen_stations = set()
    for idx, item in enumerate(scored_candidates, start=1):
        entry = dict(item)
        entry["rank"] = idx
        ranked.append(entry)

    primary = ranked[0]
    alternatives = []
    for item in ranked[1:]:
        if item["station_id"] != primary["station_id"] and item["station_id"] not in seen_stations:
            seen_stations.add(item["station_id"])
            alternatives.append(item)
        if len(alternatives) >= max(0, top_k_int - 1):
            break

    requested_station_note = None
    if clean_station and clean_station not in stations_dict:
        requested_station_note = (
            f"Requested station '{clean_station}' has no historical records in imported ACN-Data; "
            "recommendations were generated from historical stations in the dataset."
        )

    assumptions = [
        f"Estimated duration assumes {power_kw:.1f} kW effective Level-2 AC delivery (predicted kWh / {power_kw:.1f} kW).",
        "Congestion and utilization are derived from historical ACN-Data arrival density and idle ratios, NOT live OCPP charger occupancy.",
        (
            f"Estimated cost uses user-configured flat tariff ({valid_tariff:.2f} per kWh), not live utility pricing."
            if valid_tariff is not None
            else "No electricity tariff configured; estimated charging cost is omitted (null)."
        ),
    ]
    if profile["data_basis"] == "synthetic_fallback":
        assumptions.append("Using synthetic ACN sample fallback because no real ACN sessions are imported.")

    return {
        "has_historical_data": True,
        "data_basis": profile["data_basis"],
        "total_historical_sessions": profile["total_sessions"],
        "live_availability_verified": False,
        "tariff_configured": valid_tariff is not None,
        "configured_tariff_per_kwh": valid_tariff,
        "requested_station_note": requested_station_note,
        "inputs": {
            "connection_hour": hour_int,
            "day_of_week": dow_int,
            "month": month_int,
            "station_id": clean_station,
            "user_id": clean_user or "UNKNOWN",
        },
        "weights_used": norm_weights,
        "assumptions": assumptions,
        "live_disclaimer": (
            "Estimated recommendation based on historical ACN-Data and configured assumptions. "
            "Real-time charger availability and live tariffs are not connected."
        ),
        "primary_recommendation": primary,
        "alternative_stations": alternatives,
        "candidates": ranked[:top_k_int],
    }
