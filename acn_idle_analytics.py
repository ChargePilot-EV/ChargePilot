"""Deep idle-time analytics for real Caltech ACN-Data EV charging sessions."""

from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional

from acn_analytics import (
    MAX_CACHE_ENTRIES,
    _cache_get,
    _cache_set,
    _percentile,
    _redis_cache_cfg,
    _to_local_datetime,
)
from acn_ingestion import parse_acn_timestamp
from cache_backend import redis_get_json, redis_set_json
from database import get_connection, init_db

_IDLE_CACHE: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()


def get_deep_idle_analytics(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Compute deep idle-time analytics from real ACN-Data sessions (is_synthetic_sample = 0):
    1. Idle-time distribution (0-30, 30-60, 60-120, 120-240, 240+ min)
    2. Active vs idle ratio (idle_minutes / connection_minutes)
    3. Station-wise idle congestion ranking
    4. Idle time by local arrival hour
    5. Known users vs anonymous (NULL user_id) comparison
    Excludes missing timestamps and negative idle/connection durations.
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
        max_imp = conn.execute(
            "SELECT MAX(id) FROM acn_dataset_imports WHERE is_synthetic_sample = 0"
        ).fetchone()[0]
        cache_key = (db_path or "__default__", real_cnt, max_imp)
        redis_url, redis_timeout = _redis_cache_cfg()
        redis_key = f"cp:idle:{real_cnt}:{max_imp}"
        if real_cnt > 0:
            cached = _cache_get(_IDLE_CACHE, cache_key)
            if cached is not None:
                return cached
            if redis_url:
                r_cached = redis_get_json(redis_key, redis_url, timeout_seconds=redis_timeout)
                if r_cached is not None:
                    _cache_set(_IDLE_CACHE, cache_key, r_cached, max_entries=MAX_CACHE_ENTRIES)
                    return r_cached

        rows = conn.execute(
            """
            SELECT s.* FROM acn_sessions s
            JOIN acn_dataset_imports i ON s.import_id = i.id
            WHERE i.is_synthetic_sample = 0
            ORDER BY s.connection_time ASC
            """
        ).fetchall()
        sessions = [dict(r) for r in rows]
    finally:
        conn.close()

    if not sessions:
        return {
            "has_data": False,
            "total_real_sessions": 0,
            "valid_idle_sessions": 0,
            "excluded_sessions": 0,
            "idle_distribution": {
                "0-30 min": 0,
                "30-60 min": 0,
                "60-120 min": 0,
                "120-240 min": 0,
                "240+ min": 0,
            },
            "active_vs_idle": {
                "avg_connection_min": 0.0,
                "avg_active_min": 0.0,
                "avg_idle_min": 0.0,
                "avg_idle_ratio": 0.0,
                "median_idle_ratio": 0.0,
                "overall_idle_share_pct": 0.0,
            },
            "station_congestion": [],
            "hourly_idle": [{"hour": h, "label": f"{h:02d}:00", "valid_sessions": 0, "avg_idle_min": 0.0} for h in range(24)],
            "user_comparison": {
                "known_users": {"valid_sessions": 0, "avg_idle_min": 0.0, "median_idle_min": 0.0, "avg_idle_ratio": 0.0, "long_idle_pct": 0.0},
                "anonymous_users": {"valid_sessions": 0, "avg_idle_min": 0.0, "median_idle_min": 0.0, "avg_idle_ratio": 0.0, "long_idle_pct": 0.0},
            },
        }

    buckets = {
        "0-30 min": 0,
        "30-60 min": 0,
        "60-120 min": 0,
        "120-240 min": 0,
        "240+ min": 0,
    }

    valid_records: List[Dict[str, Any]] = []
    excluded_count = 0

    station_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    hourly_map: Dict[int, List[float]] = defaultdict(list)
    known_list: List[Dict[str, Any]] = []
    anon_list: List[Dict[str, Any]] = []

    for s in sessions:
        conn_dt = parse_acn_timestamp(s.get("connection_time"))
        disc_dt = parse_acn_timestamp(s.get("disconnect_time"))
        done_dt = parse_acn_timestamp(s.get("done_charging_time"))

        if conn_dt is None or disc_dt is None or done_dt is None:
            excluded_count += 1
            continue

        idle_min = (disc_dt - done_dt).total_seconds() / 60.0
        conn_min = (disc_dt - conn_dt).total_seconds() / 60.0
        active_min = (done_dt - conn_dt).total_seconds() / 60.0

        # Exclude negative idle, negative active, or non-positive connection durations
        if idle_min < 0.0 or active_min < 0.0 or conn_min <= 0.0:
            excluded_count += 1
            continue

        idle_ratio = min(1.0, idle_min / conn_min)

        if idle_min < 30.0:
            buckets["0-30 min"] += 1
        elif idle_min < 60.0:
            buckets["30-60 min"] += 1
        elif idle_min < 120.0:
            buckets["60-120 min"] += 1
        elif idle_min < 240.0:
            buckets["120-240 min"] += 1
        else:
            buckets["240+ min"] += 1

        local_dt = _to_local_datetime(conn_dt, s.get("timezone"))
        rec = {
            "session_id": s["session_id"],
            "station_id": s["station_id"],
            "idle_minutes": idle_min,
            "connection_minutes": conn_min,
            "active_minutes": active_min,
            "idle_ratio": idle_ratio,
            "local_hour": local_dt.hour,
            "has_user": bool(s.get("user_id") and str(s["user_id"]).strip()),
        }
        valid_records.append(rec)
        station_map[rec["station_id"]].append(rec)
        hourly_map[rec["local_hour"]].append(idle_min)
        if rec["has_user"]:
            known_list.append(rec)
        else:
            anon_list.append(rec)

    if not valid_records:
        return {
            "has_data": False,
            "total_real_sessions": len(sessions),
            "valid_idle_sessions": 0,
            "excluded_sessions": excluded_count,
            "idle_distribution": buckets,
            "active_vs_idle": {
                "avg_connection_min": 0.0,
                "avg_active_min": 0.0,
                "avg_idle_min": 0.0,
                "avg_idle_ratio": 0.0,
                "median_idle_ratio": 0.0,
                "overall_idle_share_pct": 0.0,
            },
            "station_congestion": [],
            "hourly_idle": [{"hour": h, "label": f"{h:02d}:00", "valid_sessions": 0, "avg_idle_min": 0.0} for h in range(24)],
            "user_comparison": {
                "known_users": {"valid_sessions": 0, "avg_idle_min": 0.0, "median_idle_min": 0.0, "avg_idle_ratio": 0.0, "long_idle_pct": 0.0},
                "anonymous_users": {"valid_sessions": 0, "avg_idle_min": 0.0, "median_idle_min": 0.0, "avg_idle_ratio": 0.0, "long_idle_pct": 0.0},
            },
        }

    n_valid = len(valid_records)
    sum_conn = sum(r["connection_minutes"] for r in valid_records)
    sum_act = sum(r["active_minutes"] for r in valid_records)
    sum_idle = sum(r["idle_minutes"] for r in valid_records)
    ratios = sorted(r["idle_ratio"] for r in valid_records)

    station_congestion: List[Dict[str, Any]] = []
    for st_id, items in station_map.items():
        st_idle = sum(i["idle_minutes"] for i in items)
        long_cnt = sum(1 for i in items if i["idle_minutes"] >= 120.0)
        station_congestion.append(
            {
                "station_id": st_id,
                "valid_sessions": len(items),
                "avg_idle_min": round(st_idle / len(items), 2),
                "total_idle_hours": round(st_idle / 60.0, 2),
                "long_idle_pct": round((long_cnt / len(items)) * 100.0, 1),
            }
        )
    station_congestion.sort(key=lambda x: x["total_idle_hours"], reverse=True)

    hourly_idle = []
    for h in range(24):
        vals = hourly_map.get(h, [])
        hourly_idle.append(
            {
                "hour": h,
                "label": f"{h:02d}:00",
                "valid_sessions": len(vals),
                "avg_idle_min": round(sum(vals) / len(vals), 2) if vals else 0.0,
            }
        )

    def _summarize_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {
                "valid_sessions": 0,
                "avg_idle_min": 0.0,
                "median_idle_min": 0.0,
                "avg_idle_ratio": 0.0,
                "long_idle_pct": 0.0,
            }
        idles = sorted(i["idle_minutes"] for i in items)
        long_c = sum(1 for i in items if i["idle_minutes"] >= 120.0)
        return {
            "valid_sessions": len(items),
            "avg_idle_min": round(sum(idles) / len(items), 2),
            "median_idle_min": round(_percentile(idles, 50.0), 2),
            "avg_idle_ratio": round(sum(i["idle_ratio"] for i in items) / len(items), 4),
            "long_idle_pct": round((long_c / len(items)) * 100.0, 1),
        }

    result = {
        "has_data": True,
        "total_real_sessions": len(sessions),
        "valid_idle_sessions": n_valid,
        "excluded_sessions": excluded_count,
        "idle_distribution": buckets,
        "active_vs_idle": {
            "avg_connection_min": round(sum_conn / n_valid, 2),
            "avg_active_min": round(sum_act / n_valid, 2),
            "avg_idle_min": round(sum_idle / n_valid, 2),
            "avg_idle_ratio": round(sum(ratios) / n_valid, 4),
            "median_idle_ratio": round(_percentile(ratios, 50.0), 4),
            "overall_idle_share_pct": round((sum_idle / sum_conn) * 100.0, 1),
        },
        "station_congestion": station_congestion,
        "hourly_idle": hourly_idle,
        "user_comparison": {
            "known_users": _summarize_group(known_list),
            "anonymous_users": _summarize_group(anon_list),
        },
    }
    _cache_set(_IDLE_CACHE, cache_key, result, max_entries=MAX_CACHE_ENTRIES)
    if redis_url and real_cnt > 0:
        redis_set_json(
            redis_key,
            result,
            ttl_seconds=3600,
            redis_url=redis_url,
            timeout_seconds=redis_timeout,
        )
    return result
