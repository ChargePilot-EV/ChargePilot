"""Milestone 4 support monitoring. All ticket metrics use the selected UTC creation dates."""
import hashlib
import json
from contextlib import closing
from pathlib import Path
from datetime import datetime, timedelta, timezone

from database import get_connection, utc_now_iso

BENCHMARK = Path(__file__).with_name("models") / "ticket_cv.json"


def review_reasons(priority, confidence, requested=False, failed=False, attempts=0):
    reasons = []
    if priority == "P1":
        reasons.append("Critical priority")
    if confidence < 0.70:
        reasons.append("Combined confidence below 70%")
    if requested:
        reasons.append("Driver requested a person")
    if failed:
        reasons.append("Resolution failed")
    if attempts >= 3:
        reasons.append("Three or more attempts")
    return reasons


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def start_tracking(path, tid, token, requested, attempts):
    with closing(get_connection(path)) as db, db:
        db.execute("""INSERT INTO support_outcomes(ticket_id,owner_hash,requested,attempts)
                      VALUES(?,?,?,?)""", (tid, digest(token), requested, attempts))


def record_triage(path, tid, elapsed):
    with closing(get_connection(path)) as db, db:
        db.execute("INSERT OR IGNORE INTO support_outcomes(ticket_id) VALUES(?)", (tid,))
        row = db.execute("""SELECT t.*,o.requested,o.attempts FROM tickets t
            JOIN support_outcomes o USING(ticket_id) WHERE ticket_id=?""", (tid,)).fetchone()
        reasons = review_reasons(row["priority"], row["combined_confidence"] or 0,
                                 row["requested"], False, row["attempts"])
        db.execute("UPDATE support_outcomes SET response_ms=? WHERE ticket_id=?", (elapsed, tid))
        if reasons:
            route(db, tid, reasons)


def route(db, tid, reasons):
    reason = " · ".join(reasons)
    db.execute("""UPDATE tickets SET escalated=1,
        status=CASE WHEN status='Pending Approval' THEN status ELSE 'Escalated' END,
        escalation_reason=CASE WHEN coalesce(escalation_reason,'')='' THEN ?
        ELSE escalation_reason || ' ' || ? END, updated_at=? WHERE ticket_id=?""",
        (reason, reason, utc_now_iso(), tid))
    db.execute("""INSERT INTO audit_logs(ticket_id,event_type,actor,details,created_at)
        VALUES(?, 'SUPPORT_REVIEW', 'ChargePilot', ?, ?)""", (tid, reason, utc_now_iso()))


def feedback(path, tid, token, rating, outcome):
    """Keep one rating per ticket. Waiting is provisional and failed fixes can reopen."""
    if not token or rating not in range(1, 6) or outcome not in ('yes', 'no', 'human', 'waiting'):
        return False
    with closing(get_connection(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("""SELECT status,feedback FROM tickets JOIN support_outcomes USING(ticket_id)
            WHERE ticket_id=? AND owner_hash=?""", (tid,digest(token))).fetchone()
        if not row:
            return False
        complete = row['status'] in ('Resolved','Closed')
        previous = row['feedback']
        if complete and previous == 'yes' and outcome not in ('no','human'):
            return False
        if not complete and previous in ('no','human') and outcome in ('no','human','waiting'):
            return False
        if outcome == 'waiting' and (complete or previous == 'waiting'):
            return False
        stamp = utc_now_iso()
        event = 'DRIVER_FEEDBACK'
        if outcome in ('no','human'):
            if complete:
                event = 'DRIVER_REOPENED'
            route(db,tid,["Resolution failed" if outcome == 'no' else "Driver requested a person"])
        elif outcome == 'yes':
            pending = db.execute("""SELECT 1 FROM actions WHERE ticket_id=?
                AND requires_approval=1 AND approval_status='Pending'""",(tid,)).fetchone()
            if pending or row['status']=='Pending Approval':
                # Older clients may still submit Yes while approval is outstanding.
                outcome = 'waiting'
            elif not complete:
                changed = db.execute("""UPDATE tickets SET status='Resolved',updated_at=?
                    WHERE ticket_id=? AND status='In Review' AND escalated=0
                    AND NOT EXISTS(SELECT 1 FROM actions WHERE ticket_id=? AND requires_approval=1)
                    AND NOT EXISTS(SELECT 1 FROM audit_logs WHERE ticket_id=?
                        AND event_type IN ('STATUS_UPDATED','ACTION_APPROVED','ACTION_REJECTED','DRIVER_REPLY'))""",
                    (stamp, tid, tid, tid))
                if changed.rowcount:
                    db.execute('UPDATE support_outcomes SET ai_resolved=1 WHERE ticket_id=?',(tid,))
                else:
                    return False
        db.execute("UPDATE support_outcomes SET rating=?,feedback=? WHERE ticket_id=?",(rating,outcome,tid))
        db.execute('UPDATE tickets SET updated_at=? WHERE ticket_id=?',(stamp,tid))
        db.execute("""INSERT INTO audit_logs(ticket_id,event_type,actor,details,created_at)
            VALUES(?,?,'Driver',?,?)""", (tid,event,f"{rating}/5 · {outcome}",stamp))
        return True


PERIODS = {"all": None, "today": 1, "7d": 7, "30d": 30}


def dashboard(path, period="all", *, now=None):
    """Filter by UTC ticket creation date. Availability is always a rolling day."""
    if period not in PERIODS:
        period = "all"
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today = now.date()
    days = PERIODS[period]
    start = (today - timedelta(days=days - 1)).isoformat() if days else ""
    end = (today + timedelta(days=1)).isoformat()
    chart_start = today - timedelta(days=(days or 7) - 1)
    with closing(get_connection(path)) as db:
        db.execute("BEGIN")
        data = dict(db.execute("""
            SELECT count(*) AS total, count(rating) AS ratings, round(avg(rating),2) AS csat,
                round(avg(response_ms),1) AS latency_ms, count(response_ms) AS measured,
                round(avg((julianday(replace(resolved_at,' UTC','')) -
                           julianday(replace(created_at,' UTC','')))*86400),1) AS resolution_sec,
                count(resolved_at) AS timed,
                count(CASE WHEN ai_resolved=1 AND status IN ('Resolved','Closed') THEN 1 END) AS ai_count,
                count(CASE WHEN feedback='yes' AND status IN ('Resolved','Closed') THEN 1 END) AS confirmed_count,
                count(CASE WHEN retrieval_similarity>=0.20 THEN 1 END) AS covered,
                count(retrieval_similarity) AS scored, round(avg(retrieval_similarity)*100,1) AS avg_similarity,
                count(CASE WHEN status NOT IN ('Closed','Resolved') AND (escalated=1 OR status IN ('Escalated','Pending Approval')) THEN 1 END) AS waiting
            FROM tickets LEFT JOIN support_outcomes USING(ticket_id)
            WHERE created_at >= ? AND created_at < ?""", (start, end)).fetchone())
        data["period"] = period
        for metric, numerator in (("ai_rate", "ai_count"), ("success", "confirmed_count"), ("coverage", "covered")):
            data[metric] = round(100 * data[numerator] / data["total"], 1) if data["total"] else None

        # Count each UTC minute once, even when a second monitor is running.
        minute = now.replace(second=0, microsecond=0, tzinfo=None)
        bounds = ((minute - timedelta(minutes=1439)).isoformat(" "),
                  (minute + timedelta(minutes=1)).isoformat(" "))
        data.update(dict(db.execute("""
            WITH samples AS (
              SELECT max(checked_at) AS stamp, min(ok) AS ready FROM service_checks
              WHERE checked_at >= ? AND checked_at < ? AND ok IS NOT NULL
              GROUP BY substr(checked_at,1,16))
            SELECT count(*) AS probes, coalesce(sum(ready),0) AS passed,
                   count(*) - coalesce(sum(ready),0) AS failed,
                   round(100*avg(ready),1) AS uptime, max(stamp) AS last_probe FROM samples
            """, bounds).fetchone()))
        data["monitor_coverage"] = round(100 * data["probes"] / 1440, 1)
        activity = {}
        for field, alias in (("created_at", "incoming"), ("resolved_at", "finished")):
            for day, count in db.execute(f"""
                SELECT substr({field},1,10), count(*) FROM tickets LEFT JOIN support_outcomes USING(ticket_id)
                WHERE created_at>=? AND created_at<? AND {field}>=? AND {field}<? GROUP BY 1
                """, (start, end, chart_start.isoformat(), end)):
                activity.setdefault(day, {})[alias] = count
        data["week"] = []
        for offset in range(days or 7):
            day = chart_start + timedelta(days=offset)
            counts = activity.get(day.isoformat(), {})
            data["week"].append(dict(day=day.isoformat(), label=day.strftime("%d/%m"),
                                     incoming=counts.get("incoming", 0), finished=counts.get("finished", 0)))
        data["peak"] = max(1, max(max(x["incoming"], x["finished"]) for x in data["week"]))
        data["queue"] = [dict(x) for x in db.execute("""
            SELECT ticket_id,priority,status,escalation_reason FROM tickets
            WHERE created_at>=? AND created_at<? AND (escalated=1 OR status IN ('Escalated','Pending Approval'))
              AND status NOT IN ('Closed','Resolved') ORDER BY priority,created_at LIMIT 10""", (start, end))]
    data["cv"] = json.loads(BENCHMARK.read_text()) if BENCHMARK.exists() else {}
    return data


if __name__ == "__main__":
    from classifier import evaluate_classifier
    result = evaluate_classifier()
    scores = result['classification_report']['macro avg']
    BENCHMARK.write_text(json.dumps(dict(samples=result['num_samples'],
        accuracy=round(result['accuracy']*100, 2), precision=round(scores['precision']*100, 2),
        recall=round(scores['recall']*100, 2), f1=round(result['macro_f1']*100, 2)), indent=2))
