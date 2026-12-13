"""Real-world EV charging session analytics for imported Caltech ACN-Data."""

from collections import OrderedDict, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flask import current_app, has_app_context

from acn_ingestion import parse_acn_timestamp
from cache_backend import redis_get_json, redis_set_json
from database import get_connection, init_db


def _percentile(sorted_vals: List[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) on a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _median(vals: List[float]) -> float:
    """Compute median on a list of floats; returns 0.0 if empty."""
    if not vals:
        return 0.0
    return round(_percentile(sorted(vals), 50.0), 2)


def _is_us_dst(utc_dt: datetime, std_offset_hours: int) -> bool:
    """Determine US DST (2nd Sunday in March 02:00 local to 1st Sunday in Nov 02:00 local)."""
    year = utc_dt.year
    # 2nd Sunday of March
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    mar_second_sun = 1 + ((6 - mar1.weekday()) % 7) + 7
    dst_start = datetime(year, 3, mar_second_sun, 2, 0, tzinfo=timezone.utc) - timedelta(hours=std_offset_hours)
    # 1st Sunday of November
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    nov_first_sun = 1 + ((6 - nov1.weekday()) % 7)
    dst_end = datetime(year, 11, nov_first_sun, 2, 0, tzinfo=timezone.utc) - timedelta(hours=std_offset_hours + 1)
    return dst_start <= utc_dt < dst_end


_FALLBACK_TZ_STD_HOURS = {
    "America/Los_Angeles": -8,
    "US/Pacific": -8,
    "America/Denver": -7,
    "America/Chicago": -6,
    "America/New_York": -5,
    "UTC": 0,
    "GMT": 0,
}


_TZ_CACHE: Dict[str, Optional[ZoneInfo]] = {}
MAX_CACHE_ENTRIES = 8
_ANALYTICS_CACHE: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()


def _cache_get(cache: "OrderedDict[Any, Dict[str, Any]]", key: Any) -> Optional[Dict[str, Any]]:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _redis_cache_cfg() -> Tuple[str, float]:
    if not has_app_context():
        return "", 1.5
    return (
        (current_app.config.get("REDIS_URL") or "").strip(),
        float(current_app.config.get("REDIS_TIMEOUT_SECONDS", 1.5)),
    )


def _cache_set(
    cache: "OrderedDict[Any, Dict[str, Any]]",
    key: Any,
    value: Dict[str, Any],
    max_entries: int = MAX_CACHE_ENTRIES,
) -> None:
    if key in cache:
        cache.move_to_end(key)
    elif len(cache) >= max_entries:
        cache.popitem(last=False)
    cache[key] = value


def _to_local_datetime(utc_dt: datetime, tz_name: Optional[str]) -> datetime:
    """
    Convert a UTC datetime to the session's local timezone.
    Uses cached ZoneInfo when available, with a DST-aware fallback for Windows systems without tzdata.
    """
    if not tz_name:
        return utc_dt
    clean_tz = tz_name.strip()
    if clean_tz not in _TZ_CACHE:
        try:
            _TZ_CACHE[clean_tz] = ZoneInfo(clean_tz)
        except (ZoneInfoNotFoundError, ValueError):
            _TZ_CACHE[clean_tz] = None

    zi = _TZ_CACHE[clean_tz]
    if zi is not None:
        return utc_dt.astimezone(zi)
    if clean_tz in _FALLBACK_TZ_STD_HOURS:
        std_h = _FALLBACK_TZ_STD_HOURS[clean_tz]
        offset_h = std_h + (1 if std_h < 0 and _is_us_dst(utc_dt, std_h) else 0)
        return utc_dt.astimezone(timezone(timedelta(hours=offset_h)))
    return utc_dt


def _bucket_duration_hours(minutes: float) -> str:
    """Map duration in minutes into readable hour buckets."""
    if minutes < 60.0:
        return "< 1h"
    if minutes < 120.0:
        return "1-2h"
    if minutes < 240.0:
        return "2-4h"
    if minutes < 480.0:
        return "4-8h"
    return "8h+"


def _detect_iqr_outliers(
    records: List[Dict[str, Any]],
    value_key: str,
    unit_label: str,
    high_label: str,
    low_label: str,
    max_items: int = 25,
) -> Dict[str, Any]:
    """
    Identify statistical outliers on a numeric metric using the 1.5 * IQR rule.
    Explicitly distinguishes statistical anomalies from confirmed equipment failures.
    """
    valid = [r for r in records if r.get(value_key) is not None]
    if len(valid) < 4:
        return {
            "method": "IQR (1.5x)",
            "unit": unit_label,
            "sample_size": len(valid),
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outliers": [],
            "all_outlier_session_ids": [],
        }

    vals = sorted(float(r[value_key]) for r in valid)
    q1 = _percentile(vals, 25.0)
    q3 = _percentile(vals, 75.0)
    iqr = q3 - q1
    lower_bound = max(0.0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr

    outliers: List[Dict[str, Any]] = []
    for r in valid:
        val = float(r[value_key])
        if val > upper_bound or (iqr > 0 and val < lower_bound):
            direction = high_label if val > upper_bound else low_label
            outliers.append(
                {
                    "session_id": r["session_id"],
                    "station_id": r["station_id"],
                    "connection_time": r["connection_time"],
                    "value": round(val, 2),
                    "kwh_delivered": r["kwh_delivered"],
                    "duration_minutes": r["duration_minutes"],
                    "anomaly_type": direction,
                    "note": (
                        "Statistical anomaly (1.5x IQR) only — NOT a confirmed equipment failure."
                    ),
                }
            )

    outliers.sort(key=lambda x: x["value"], reverse=True)
    return {
        "method": "IQR (1.5x)",
        "unit": unit_label,
        "sample_size": len(valid),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outlier_count": len(outliers),
        "outliers": outliers[:max_items],
        "all_outlier_session_ids": [o["session_id"] for o in outliers],
    }


def detect_energy_outliers_iqr(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Backward-compatible helper for 1.5x IQR energy outlier detection."""
    return _detect_iqr_outliers(
        records=sessions,
        value_key="kwh_delivered",
        unit_label="kWh",
        high_label="High Energy Outlier",
        low_label="Low Energy Outlier",
    )


def get_acn_analytics(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Compute all six real-world ACN-Data analytics modules from SQLite.
    When real ACN-Data (is_synthetic_sample = 0) exists, primary analytics use ONLY real rows.
    Falls back to synthetic sample data only when no real ACN-Data has been imported.
    """
    init_db(db_path=db_path)
    conn = get_connection(db_path)
    try:
        real_count = conn.execute(
            """
            SELECT COUNT(*) FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = 0
            """
        ).fetchone()[0]

        synthetic_count = conn.execute(
            """
            SELECT COUNT(*) FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = 1
            """
        ).fetchone()[0]

        if real_count > 0:
            latest_import_row = conn.execute(
                "SELECT * FROM acn_dataset_imports WHERE is_synthetic_sample = 0 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            latest_id = latest_import_row["id"] if latest_import_row else None
            cache_key = (db_path or "__default__", real_count, synthetic_count, latest_id, "real")
            cached = _cache_get(_ANALYTICS_CACHE, cache_key)
            if cached is not None:
                return cached
            redis_url, redis_timeout = _redis_cache_cfg()
            redis_key = f"cp:acn:{real_count}:{synthetic_count}:{latest_id}:real"
            if redis_url:
                r_cached = redis_get_json(redis_key, redis_url, timeout_seconds=redis_timeout)
                if r_cached is not None:
                    _cache_set(_ANALYTICS_CACHE, cache_key, r_cached)
                    return r_cached
            session_rows = conn.execute(
                """
                SELECT s.* FROM acn_sessions s
                JOIN acn_dataset_imports i ON s.import_id = i.id
                WHERE i.is_synthetic_sample = 0
                ORDER BY s.connection_time ASC
                """
            ).fetchall()
            data_scope = "Real Caltech ACN-Data"
        else:
            latest_import_row = conn.execute(
                "SELECT * FROM acn_dataset_imports ORDER BY id DESC LIMIT 1"
            ).fetchone()
            latest_id = latest_import_row["id"] if latest_import_row else None
            cache_key = (db_path or "__default__", real_count, synthetic_count, latest_id, "fallback")
            cached = _cache_get(_ANALYTICS_CACHE, cache_key)
            if cached is not None:
                return cached
            redis_url, redis_timeout = _redis_cache_cfg()
            redis_key = f"cp:acn:{real_count}:{synthetic_count}:{latest_id}:fallback"
            if redis_url:
                r_cached = redis_get_json(redis_key, redis_url, timeout_seconds=redis_timeout)
                if r_cached is not None:
                    _cache_set(_ANALYTICS_CACHE, cache_key, r_cached)
                    return r_cached
            session_rows = conn.execute(
                "SELECT * FROM acn_sessions ORDER BY connection_time ASC"
            ).fetchall()
            data_scope = "Synthetic Sample Data (Fallback)" if synthetic_count > 0 else "No Data"

        latest_import = dict(latest_import_row) if latest_import_row else None
        sessions = [dict(r) for r in session_rows]
    finally:
        conn.close()

    total_sessions = len(sessions)
    if total_sessions == 0:
        empty_iqr = {
            "method": "IQR (1.5x)",
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outliers": [],
            "all_outlier_session_ids": [],
        }
        return {
            "has_data": False,
            "data_scope": data_scope,
            "real_session_count": real_count,
            "synthetic_session_count": synthetic_count,
            "latest_import": latest_import,
            "total_sessions": 0,
            "total_kwh": 0.0,
            "avg_kwh": 0.0,
            "median_kwh": 0.0,
            "avg_duration_minutes": 0.0,
            "overview": {
                "total_sessions": 0,
                "total_kwh": 0.0,
                "avg_kwh": 0.0,
                "median_kwh": 0.0,
                "unique_stations": 0,
                "unique_spaces": 0,
                "unique_users": 0,
                "missing_user_count": 0,
            },
            "station_stats": [],
            "top_stations_by_volume": [],
            "top_stations_by_energy": [],
            "energy_distribution": {"0-5 kWh": 0, "5-15 kWh": 0, "15-30 kWh": 0, "30+ kWh": 0},
            "duration_analysis": {
                "valid_connection_sessions": 0,
                "avg_connection_minutes": 0.0,
                "median_connection_minutes": 0.0,
                "valid_active_sessions": 0,
                "avg_active_minutes": 0.0,
                "median_active_minutes": 0.0,
                "connection_distribution": {"< 1h": 0, "1-2h": 0, "2-4h": 0, "4-8h": 0, "8h+": 0},
                "active_distribution": {"< 1h": 0, "1-2h": 0, "2-4h": 0, "4-8h": 0, "8h+": 0},
            },
            "idle_analysis": {
                "valid_idle_sessions": 0,
                "excluded_missing_or_negative": 0,
                "avg_idle_minutes": 0.0,
                "median_idle_minutes": 0.0,
                "long_idle_threshold_min": 120.0,
                "long_idle_count": 0,
                "long_idle_sessions": [],
            },
            "peak_hour_analysis": {
                "timezone_note": "Grouped in local station timezone when available.",
                "peak_hour": None,
                "peak_energy_hour": None,
                "hourly_activity": [{"hour": h, "label": f"{h:02d}:00", "sessions": 0, "total_kwh": 0.0} for h in range(24)],
                "weekday_activity": [],
                "monthly_activity": [],
            },
            "daily_activity": [],
            "outlier_analysis": empty_iqr,
            "anomalies": {
                "energy": empty_iqr,
                "duration": empty_iqr,
                "idle_time": empty_iqr,
            },
        }

    # --- 1. Dataset Overview ---
    kwh_values = [float(s["kwh_delivered"]) for s in sessions]
    total_kwh = round(sum(kwh_values), 2)
    avg_kwh = round(total_kwh / total_sessions, 2)
    median_kwh = _median(kwh_values)

    unique_stations = len({s["station_id"] for s in sessions if s.get("station_id")})
    unique_spaces = len({s["space_id"] for s in sessions if s.get("space_id")})
    unique_users = len({s["user_id"] for s in sessions if s.get("user_id")})
    missing_user_count = sum(1 for s in sessions if not s.get("user_id"))

    # --- Enrich durations, idle time, and local time in a single pass ---
    conn_durations: List[float] = []
    active_durations: List[float] = []
    idle_durations: List[float] = []
    excluded_idle_count = 0

    conn_dist = {"< 1h": 0, "1-2h": 0, "2-4h": 0, "4-8h": 0, "8h+": 0}
    active_dist = {"< 1h": 0, "1-2h": 0, "2-4h": 0, "4-8h": 0, "8h+": 0}
    energy_buckets = {"0-5 kWh": 0, "5-15 kWh": 0, "15-30 kWh": 0, "30+ kWh": 0}

    hourly_map: Dict[int, Dict[str, Any]] = {
        h: {"hour": h, "label": f"{h:02d}:00", "sessions": 0, "total_kwh": 0.0}
        for h in range(24)
    }
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekday_map: Dict[int, Dict[str, Any]] = {
        d: {"day": weekday_names[d], "sessions": 0, "total_kwh": 0.0}
        for d in range(7)
    }
    monthly_map: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"sessions": 0, "total_kwh": 0.0})
    daily_map: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"sessions": 0, "total_kwh": 0.0})

    station_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    enriched_sessions: List[Dict[str, Any]] = []
    long_idle_candidates: List[Dict[str, Any]] = []

    for s in sessions:
        kwh = float(s["kwh_delivered"])
        if kwh < 5.0:
            energy_buckets["0-5 kWh"] += 1
        elif kwh < 15.0:
            energy_buckets["5-15 kWh"] += 1
        elif kwh < 30.0:
            energy_buckets["15-30 kWh"] += 1
        else:
            energy_buckets["30+ kWh"] += 1

        conn_dt = parse_acn_timestamp(s.get("connection_time"))
        disc_dt = parse_acn_timestamp(s.get("disconnect_time"))
        done_dt = parse_acn_timestamp(s.get("done_charging_time"))

        # Connection duration (disconnect - connection)
        conn_min: Optional[float] = None
        if s.get("duration_minutes") is not None and float(s["duration_minutes"]) >= 0:
            conn_min = round(float(s["duration_minutes"]), 2)
        elif conn_dt and disc_dt and disc_dt >= conn_dt:
            conn_min = round((disc_dt - conn_dt).total_seconds() / 60.0, 2)

        if conn_min is not None:
            conn_durations.append(conn_min)
            conn_dist[_bucket_duration_hours(conn_min)] += 1

        # Active charging duration (doneChargingTime - connectionTime)
        active_min: Optional[float] = None
        if conn_dt and done_dt and done_dt >= conn_dt:
            active_min = round((done_dt - conn_dt).total_seconds() / 60.0, 2)
            active_durations.append(active_min)
            active_dist[_bucket_duration_hours(active_min)] += 1

        # Idle time (disconnectTime - doneChargingTime), excluding missing & negative
        idle_min: Optional[float] = None
        if disc_dt is not None and done_dt is not None and disc_dt >= done_dt:
            idle_min = round((disc_dt - done_dt).total_seconds() / 60.0, 2)
            idle_durations.append(idle_min)
            if idle_min >= 120.0:
                long_idle_candidates.append(
                    {
                        "session_id": s["session_id"],
                        "station_id": s["station_id"],
                        "kwh_delivered": kwh,
                        "active_minutes": active_min,
                        "idle_minutes": idle_min,
                        "connection_minutes": conn_min,
                    }
                )
        else:
            excluded_idle_count += 1

        # Timezone-aware peak-hour, weekday, monthly, daily grouping
        if conn_dt is not None:
            local_dt = _to_local_datetime(conn_dt, s.get("timezone"))
            hr = local_dt.hour
            wd = local_dt.weekday()
            mo = local_dt.strftime("%Y-%m")
            dy = local_dt.strftime("%Y-%m-%d")

            hourly_map[hr]["sessions"] += 1
            hourly_map[hr]["total_kwh"] += kwh
            weekday_map[wd]["sessions"] += 1
            weekday_map[wd]["total_kwh"] += kwh
            monthly_map[mo]["sessions"] += 1
            monthly_map[mo]["total_kwh"] += kwh
            daily_map[dy]["sessions"] += 1
            daily_map[dy]["total_kwh"] += kwh

        enriched = {
            **s,
            "connection_minutes": conn_min,
            "active_minutes": active_min,
            "idle_minutes": idle_min,
        }
        enriched_sessions.append(enriched)
        station_groups[s["station_id"]].append(enriched)

    # --- 2. Station-wise Analysis & Separate Rankings ---
    station_stats: List[Dict[str, Any]] = []
    for station_id, items in sorted(station_groups.items()):
        s_kwh = sum(float(i["kwh_delivered"]) for i in items)
        s_durs = [float(i["connection_minutes"]) for i in items if i["connection_minutes"] is not None]
        s_acts = [float(i["active_minutes"]) for i in items if i["active_minutes"] is not None]
        station_stats.append(
            {
                "station_id": station_id,
                "session_count": len(items),
                "total_kwh": round(s_kwh, 2),
                "avg_kwh": round(s_kwh / len(items), 2),
                "avg_duration_minutes": round(sum(s_durs) / len(s_durs), 2) if s_durs else None,
                "avg_active_minutes": round(sum(s_acts) / len(s_acts), 2) if s_acts else None,
            }
        )

    by_volume = sorted(station_stats, key=lambda x: (x["session_count"], x["total_kwh"]), reverse=True)
    for idx, st in enumerate(by_volume, start=1):
        st["rank_by_volume"] = idx

    by_energy = sorted(station_stats, key=lambda x: (x["total_kwh"], x["session_count"]), reverse=True)
    for idx, st in enumerate(by_energy, start=1):
        st["rank_by_energy"] = idx

    # --- 3. Duration Analysis ---
    avg_conn = round(sum(conn_durations) / len(conn_durations), 2) if conn_durations else 0.0
    avg_act = round(sum(active_durations) / len(active_durations), 2) if active_durations else 0.0

    # --- 4. Idle Time Analysis ---
    avg_idle = round(sum(idle_durations) / len(idle_durations), 2) if idle_durations else 0.0
    long_idle_candidates.sort(key=lambda x: x["idle_minutes"], reverse=True)

    # --- 5. Peak-Hour, Weekday, Monthly, Daily ---
    hourly_activity = [
        {
            "hour": h,
            "label": hourly_map[h]["label"],
            "sessions": hourly_map[h]["sessions"],
            "total_kwh": round(hourly_map[h]["total_kwh"], 2),
        }
        for h in range(24)
    ]
    peak_hour_entry = max(hourly_activity, key=lambda x: x["sessions"])
    peak_energy_entry = max(hourly_activity, key=lambda x: x["total_kwh"])

    weekday_activity = [
        {
            "day": weekday_map[d]["day"],
            "sessions": weekday_map[d]["sessions"],
            "total_kwh": round(weekday_map[d]["total_kwh"], 2),
        }
        for d in range(7)
    ]
    monthly_activity = [
        {
            "month": mo,
            "sessions": vals["sessions"],
            "total_kwh": round(vals["total_kwh"], 2),
        }
        for mo, vals in sorted(monthly_map.items())
    ]
    daily_activity = [
        {
            "date": dy,
            "sessions": vals["sessions"],
            "total_kwh": round(vals["total_kwh"], 2),
        }
        for dy, vals in sorted(daily_map.items())
    ]

    # --- 6. Statistical Anomaly Detection (IQR across Energy, Duration, Idle Time) ---
    energy_outliers = _detect_iqr_outliers(
        enriched_sessions, "kwh_delivered", "kWh", "High Energy Outlier", "Low Energy Outlier"
    )
    duration_outliers = _detect_iqr_outliers(
        enriched_sessions, "connection_minutes", "min", "Long Connection Outlier", "Short Connection Outlier"
    )
    idle_outliers = _detect_iqr_outliers(
        enriched_sessions, "idle_minutes", "min", "Long Idle Outlier", "Low Idle Outlier"
    )

    result = {
        "has_data": True,
        "data_scope": data_scope,
        "real_session_count": real_count,
        "synthetic_session_count": synthetic_count,
        "latest_import": latest_import,
        "total_sessions": total_sessions,
        "total_kwh": total_kwh,
        "avg_kwh": avg_kwh,
        "median_kwh": median_kwh,
        "avg_duration_minutes": avg_conn,
        "overview": {
            "total_sessions": total_sessions,
            "total_kwh": total_kwh,
            "avg_kwh": avg_kwh,
            "median_kwh": median_kwh,
            "unique_stations": unique_stations,
            "unique_spaces": unique_spaces,
            "unique_users": unique_users,
            "missing_user_count": missing_user_count,
        },
        "station_stats": by_energy,
        "top_stations_by_volume": by_volume[:10],
        "top_stations_by_energy": by_energy[:10],
        "energy_distribution": energy_buckets,
        "duration_analysis": {
            "valid_connection_sessions": len(conn_durations),
            "avg_connection_minutes": avg_conn,
            "median_connection_minutes": _median(conn_durations),
            "valid_active_sessions": len(active_durations),
            "avg_active_minutes": avg_act,
            "median_active_minutes": _median(active_durations),
            "connection_distribution": conn_dist,
            "active_distribution": active_dist,
        },
        "idle_analysis": {
            "valid_idle_sessions": len(idle_durations),
            "excluded_missing_or_negative": excluded_idle_count,
            "avg_idle_minutes": avg_idle,
            "median_idle_minutes": _median(idle_durations),
            "long_idle_threshold_min": 120.0,
            "long_idle_count": len(long_idle_candidates),
            "long_idle_sessions": long_idle_candidates[:15],
        },
        "peak_hour_analysis": {
            "timezone_note": "Grouped in local station timezone (e.g. America/Los_Angeles) when available.",
            "peak_hour": peak_hour_entry,
            "peak_energy_hour": peak_energy_entry,
            "hourly_activity": hourly_activity,
            "weekday_activity": weekday_activity,
            "monthly_activity": monthly_activity,
        },
        "daily_activity": daily_activity,
        "outlier_analysis": energy_outliers,
        "anomalies": {
            "energy": energy_outliers,
            "duration": duration_outliers,
            "idle_time": idle_outliers,
        },
    }
    _cache_set(_ANALYTICS_CACHE, cache_key, result)
    redis_url, redis_timeout = _redis_cache_cfg()
    if redis_url and (real_count > 0 or synthetic_count > 0):
        redis_set_json(
            f"cp:acn:{cache_key[1]}:{cache_key[2]}:{cache_key[3]}:{cache_key[4]}",
            result,
            ttl_seconds=3600,
            redis_url=redis_url,
            timeout_seconds=redis_timeout,
        )
    return result
