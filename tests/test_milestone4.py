from contextlib import closing
import pytest
from app import create_app
from database import get_connection, update_ticket_status
from milestone4 import dashboard, review_reasons
from monitor_support import sample

@pytest.fixture
def site(tmp_path):
    path = str(tmp_path / "support.db")
    app = create_app(dict(TESTING=True, DATABASE_PATH=path))
    return app, path


def submit(client, **extra):
    payload = dict(driver_name="Test Driver", email="driver@example.org",
                   charger_id="CHG-MUM-309",session_id="SES-9003",payment_tx_id="TXN-5003",
                   issue_description="Using the 60 kW DC fast charger at BKC Plaza but charging speed dropped to 10 kW due to slow charging.")
    payload.update(extra)
    result = client.post('/submit-ticket',data=payload)
    assert result.status_code == 302
    assert b'Send feedback' in client.get(result.location).data
    return result.location.split('/')[-1]


def test_empty_and_auth(site):
    app,path=site
    assert dashboard(path)['uptime'] is None
    assert app.test_client().get('/support').status_code == 200
    protected=create_app(dict(TESTING=True, AUTH_ENABLED=True, DATABASE_PATH=path))
    assert protected.test_client().get('/support').status_code in (302,401,403)


def test_threshold():
    assert not review_reasons('P2',.70,attempts=2)
    assert len(review_reasons('P1',.69,True,True,3))==5


@pytest.mark.parametrize('extra',[dict(attempts='3'),dict(human='yes')])
def test_review(site,extra):
    app,path=site
    tid=submit(app.test_client(),**extra)
    assert dashboard(path)['queue'][0]['ticket_id']==tid
    assert dashboard(path)['measured']==1


def test_failed_feedback(site):
    app,path=site
    client=app.test_client()
    tid=submit(client)
    url='/feedback/'+tid
    payload=dict(rating='2',outcome='no')
    assert app.test_client().post(url,data=payload).status_code==400
    assert client.post(url,data=dict(rating='6',outcome='no')).status_code==400
    assert client.post(url,data=payload).status_code==302
    assert client.post(url,data=payload).status_code==400
    info=dashboard(path)
    assert info['csat']==2 and info['waiting']==1
    assert 'Resolution failed' in info['queue'][0]['escalation_reason']


def test_confirmed_resolution(site):
    app,path=site
    client=app.test_client()
    tid=submit(client)
    assert client.post('/feedback/'+tid,data=dict(rating='5',outcome='yes')).status_code==302
    info=dashboard(path)
    assert info['ai_rate']==info['success']==100
    assert info['timed']==1
    update_ticket_status(tid,'Closed',db_path=path)
    assert dashboard(path)['timed']==1
    update_ticket_status(tid,'Open',db_path=path)
    assert dashboard(path)['timed']==dashboard(path)['ai_rate']==0


def test_approval_protected(site):
    app,path=site
    client=app.test_client()
    tid=submit(client,charger_id='CHG-BLR-101', session_id='SES-9001',payment_tx_id='TXN-5001',
               issue_description='Paid 500 INR via UPI but charger faulted with 0 kWh.')
    client.post('/feedback/'+tid,data=dict(rating='5',outcome='yes'))
    info=dashboard(path)
    assert info['queue'][0]['status']=='Pending Approval'
    assert info['ai_rate']==0 and info['waiting']==1


def test_probes(site,monkeypatch):
    _,path=site
    def unavailable(*args,**kwargs):
        raise ConnectionError()
    monkeypatch.setattr('urllib.request.urlopen',unavailable)
    assert not sample(path,5000)
    with closing(get_connection(path)) as db, db:
        db.execute("INSERT INTO service_checks VALUES(datetime('now','-10 minutes'),1)")
        db.execute("INSERT INTO service_checks VALUES(datetime('now','-2 days'),0)")
    assert dashboard(path)['uptime']==50
