"""Driver tracking tests using isolated SQLite databases."""
import re
from contextlib import closing

import pytest
from app import create_app
from database import get_connection, update_ticket_status
from milestone4 import dashboard


@pytest.fixture
def site(tmp_path):
    path = str(tmp_path / 'drivers.db')
    return create_app(dict(TESTING=True,DATABASE_PATH=path)),path


def ticket(c, payment=False):
    data = dict(driver_name='Test Driver',email='test@example.com',charger_id='CHG-MUM-309',
                session_id='SES-9003',payment_tx_id='TXN-5003',
                issue_description='Using the 60 kW DC fast charger at BKC Plaza but charging speed dropped to 10 kW due to slow charging.')
    if payment:
        data.update(charger_id='CHG-BLR-101',session_id='SES-9001',payment_tx_id='TXN-5001',
                    issue_description='Paid 500 INR via UPI but charger faulted with 0 kWh.')
    url = c.post('/submit-ticket',data=data).location
    code = re.search(r'id="tracking-code">([0-9A-F]{32})<',c.get(url).text)[1]
    return url.split('/')[-1],code


def verify(c,tid,code,email='test@example.com'):
    return c.post('/track',data=dict(ticket_id=tid,code=code,email=email))


def rate(c,tid,outcome,n=5):
    return c.post('/feedback/'+tid,data=dict(rating=n,outcome=outcome))


def test_scoped_access(site):
    app,path = site
    a,b = app.test_client(),app.test_client()
    tid,code = ticket(a)
    second,other = ticket(a)
    assert code != other
    assert tid in a.get('/track').text and second in a.get('/track').text
    assert b.get('/confirmation/'+tid).status_code == 302
    assert b.get('/track/'+tid+'/receipt').status_code == 404
    assert verify(b,tid,other).status_code == 200
    assert verify(b,tid,code,'other@example.com').status_code == 200
    assert verify(b,tid,code.lower(),'TEST@example.com').status_code == 302
    assert second not in b.get('/track').text
    assert 'no-store' in b.get('/confirmation/'+tid).headers['Cache-Control']
    assert code in b.get('/track/'+tid+'/receipt').text
    b.post('/track/forget')
    assert b.get('/confirmation/'+tid).status_code == 302
    assert rate(b,tid,'yes').status_code == 400


def test_delayed_resolution_and_reopening(site):
    app,path = site
    a,b = app.test_client(),app.test_client()
    tid,code = ticket(a)
    assert rate(a,tid,'waiting',3).status_code==302
    assert dashboard(path)['success']==0
    verify(b,tid,code)
    assert rate(b,tid,'yes').status_code==302
    d = dashboard(path)
    assert d['success']==d['ai_rate']==100 and d['ratings']==1 and d['csat']==5
    assert rate(a,tid,'yes').status_code==400
    assert rate(b,tid,'no',2).status_code==302
    d=dashboard(path)
    assert d['waiting']==1 and d['success']==d['ai_rate']==d['timed']==0
    assert 'Reopened for review' in b.get('/confirmation/'+tid).text
    update_ticket_status(tid,'Resolved',db_path=path)
    assert rate(a,tid,'yes').status_code==302
    assert dashboard(path)['ai_rate']==0 and dashboard(path)['success']==100
    update_ticket_status(tid,'Open',db_path=path)
    update_ticket_status(tid,'Closed',db_path=path)
    assert dashboard(path)['success']==0


def test_operator_reply_and_code_rotation(site):
    app,path = site
    a,b = app.test_client(),app.test_client()
    tid,code = ticket(a)
    assert b.post('/tickets/'+tid+'/reply',data={'message':'Driver update <b>here</b>'}).status_code==302
    assert 'Driver update &lt;b&gt;' in a.get('/confirmation/'+tid).text
    assert b.post('/tickets/'+tid+'/tracking-code').status_code==400
    page=b.post('/tickets/'+tid+'/tracking-code',data={'verified':'yes'})
    new=re.search(r'tracking-code">([0-9A-F]{32})<',page.text)[1]
    assert new!=code and a.get('/confirmation/'+tid).status_code==302
    assert tid not in a.get('/track').text
    assert verify(a,tid,code).status_code==200
    assert verify(a,tid,new).status_code==302
    with closing(get_connection(path)) as db:
        assert new not in '\n'.join(db.iterdump())


def test_payment_decision_and_internal_notes(site):
    app,path=site
    c=app.test_client()
    tid,code=ticket(c,True)
    assert rate(c,tid,'waiting').status_code==302
    c.post('/tickets/'+tid+'/status',data={'status':'Closed'})
    assert dashboard(path)['waiting']==1
    with closing(get_connection(path)) as db:
        ids=[row[0] for row in db.execute('select id from actions where ticket_id=? and requires_approval=1',(tid,))]
    assert ids
    for i in ids:
        c.post(f'/actions/{i}/decision',data={'decision':'Approve','note':'Staff-only memo'})
    html=c.get('/confirmation/'+tid).text
    assert 'Staff-only memo' not in html and 'Approved' in html
    assert dashboard(path)['success']==0
    assert rate(c,tid,'yes').status_code==302
    assert dashboard(path)['success']==100 and dashboard(path)['ai_rate']==0


def test_old_tickets_and_guest_permissions(site):
    app,path=site
    a=app.test_client()
    tid,code=ticket(a)
    with closing(get_connection(path)) as db, db:
        db.execute('UPDATE support_outcomes SET owner_hash=NULL WHERE ticket_id=?',(tid,))
    guest=create_app(dict(TESTING=True,AUTH_ENABLED=True,DATABASE_PATH=path)).test_client()
    for route in ('reply','tracking-code'):
        assert guest.post('/tickets/'+tid+'/'+route,data={'verified':'yes','message':'x'}).status_code in (302,403,401)
    rep=a.post('/tickets/'+tid+'/tracking-code',data={'verified':'yes'})
    new=re.search(r'tracking-code">([0-9A-F]{32})<',rep.text)[1]
    assert verify(guest,tid,new).status_code==302
    assert 'Metric definitions and monitoring' not in a.get('/support').text
    assert 'Service monitoring' in a.get('/support').text
