"""Module 4 date, denominator and monitoring regressions."""
from contextlib import closing
from datetime import datetime, timezone, timedelta

import pytest

from app import create_app
from database import get_connection, init_db
from milestone4 import dashboard

NOW = datetime(2026, 12, 19, 11, 10, 35, tzinfo=timezone.utc)


@pytest.fixture
def path(tmp_path):
    filename = str(tmp_path / "support.db")
    init_db(filename)
    return filename


def seed(path):
    with closing(get_connection(path)) as db, db:
        for i, offset in enumerate((0, 6, 7, 29, 30)):
            stamp = (NOW - timedelta(days=offset)).strftime("%Y-%m-%d 00:00:00 UTC")
            db.execute("""INSERT INTO tickets(ticket_id,driver_name,email,charger_id,session_id,
                payment_tx_id,issue_description,status,created_at,updated_at,retrieval_similarity)
                VALUES(?, 'Demo','a@example.org','x','y','z','test',?,?,?,?)""",
                (str(i), 'Resolved' if i<2 else 'Pending Approval', stamp, stamp,
                 [0.2,0.6,None,0.1,0.5][i]))
            if i<2:
                db.execute("""INSERT INTO support_outcomes(ticket_id,rating,feedback,ai_resolved,resolved_at)
                    VALUES(?,4,'yes',?,?)""", (str(i), int(i==0), stamp))


@pytest.mark.parametrize("period,total,length", [
    ("today",1,1), ("7d",2,7), ("30d",4,30), ("all",5,7), ("unknown",5,7)])
def test_period(path, period, total, length):
    seed(path)
    d = dashboard(path, period, now=NOW)
    assert d['total'] == total
    assert d['waiting'] == len(d['queue']) == max(0,total-2)
    assert len(d['week']) == length
    assert sum(day['incoming'] for day in d['week']) == min(total, 2 if length==7 else length)
    assert d['ratings'] == d['confirmed_count'] == min(2,total)
    assert d['ai_count'] == 1 and d['ai_rate'] == round(100/total,1)


def test_similarity(path):
    seed(path)
    d = dashboard(path,'30d',now=NOW)
    assert (d['covered'],d['total'],d['coverage']) == (2,4,50)
    assert (d['scored'],d['avg_similarity']) == (3,30)
    assert d['success'] == 50 and d['ai_rate'] == 25


def test_empty_metrics(path):
    d = dashboard(path,now=NOW)
    assert d['ai_rate'] is d['success'] is d['avg_similarity'] is d['uptime'] is None
    assert d['monitor_coverage'] == d['ratings'] == 0


def test_monitoring_window(path):
    with closing(get_connection(path)) as db, db:
        def add(n,ok):
            db.execute("INSERT INTO service_checks VALUES(?,?)",
                       ((NOW-timedelta(minutes=n)).strftime("%Y-%m-%d %H:%M:00"),ok))
        for n in range(78):
            add(n,1)
        add(1440,0)
        add(-1,0)
    d=dashboard(path,'today',now=NOW)
    assert (d['probes'],d['passed'],d['failed'],d['uptime'],d['monitor_coverage'])==(78,78,0,100,5.4)
    with closing(get_connection(path)) as db, db:
        db.execute("INSERT INTO service_checks VALUES('2026-12-18 11:11:00',0)")
    d=dashboard(path,'30d',now=NOW)
    assert (d['failed'],d['probes'],d['uptime'])==(1,79,98.7)


def test_filter_links_and_api(path):
    app = create_app(dict(TESTING=True, DATABASE_PATH=path))
    client=app.test_client()
    html=client.get('/support?period=30d').get_data(as_text=True)
    assert html.count('/support?period=30d')>=2
    assert 'Monitoring coverage' in html
    assert client.get('/api/metrics?period=30d').get_json()['support']['period']=='30d'
