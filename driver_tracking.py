"""Private, per-ticket access and driver-visible updates for Module 4."""
from contextlib import closing
import secrets

from database import get_connection, utc_now_iso
from milestone4 import digest


def new_code():
    return secrets.token_hex(16).upper()


def remember(session, tid, code):
    # Use a list so signed-cookie JSON sorting does not change recency.
    items = [entry for entry in session.get('driver_tickets', []) if entry[0] != tid]
    session['driver_tickets'] = (items + [[tid, code]])[-20:]


def history(path, session):
    result = []
    with closing(get_connection(path)) as db:
        for tid, code in reversed(session.get('driver_tickets', [])):
            row = db.execute("""SELECT ticket_id,category,status,created_at FROM tickets
                JOIN support_outcomes USING(ticket_id) WHERE ticket_id=? AND owner_hash=?""",
                (tid, digest(code))).fetchone()
            if row:
                result.append(dict(row))
    return result


def lookup(path, tid, email, code):
    if len(code) != 32 or not email:
        return False
    with closing(get_connection(path)) as db:
        row = db.execute("""SELECT email FROM tickets JOIN support_outcomes USING(ticket_id)
            WHERE ticket_id=? AND owner_hash=?""", (tid, digest(code))).fetchone()
        return bool(row and row['email'].strip().casefold() == email.casefold())


def issue(path, tid, actor):
    code = new_code()
    with closing(get_connection(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if not db.execute('SELECT 1 FROM tickets WHERE ticket_id=?', (tid,)).fetchone():
            return None
        db.execute("""INSERT INTO support_outcomes(ticket_id,owner_hash) VALUES(?,?)
            ON CONFLICT(ticket_id) DO UPDATE SET owner_hash=excluded.owner_hash""", (tid,digest(code)))
        db.execute("""INSERT INTO audit_logs(ticket_id,event_type,actor,details,created_at)
            VALUES(?,'TRACKING_REISSUED',?,'Tracking code replaced after identity check',?)""",
            (tid,actor,utc_now_iso()))
    return code


def post_reply(path, tid, actor, message):
    with closing(get_connection(path)) as db, db:
        stamp = utc_now_iso()
        if not db.execute('UPDATE tickets SET updated_at=? WHERE ticket_id=?',(stamp,tid)).rowcount:
            return False
        db.execute("""INSERT INTO audit_logs(ticket_id,event_type,actor,details,created_at)
            VALUES(?,'DRIVER_REPLY',?,?,?)""", (tid,actor,message,stamp))
        return True


def access(path, tid, session):
    code = dict(session.get('driver_tickets', [])).get(tid)
    if not code:
        return None
    with closing(get_connection(path)) as db:
        row = db.execute("""SELECT rating,feedback,resolved_at FROM support_outcomes
            WHERE ticket_id=? AND owner_hash=?""", (tid, digest(code))).fetchone()
        return dict(row, code=code) if row else None


def timeline(ticket):
    # Never expose diagnostic logs, internal notes, actor names or metadata.
    titles = {'TICKET_SUBMITTED':'Ticket submitted', 'DIAGNOSTICS_COMPLETED':'Charging records checked',
              'TICKET_ESCALATED':'Sent for operator review', 'HUMAN_REVIEW_ROUTED':'Sent for review',
              'ACTION_APPROVED':'Operator approved a simulated action',
              'ACTION_REJECTED':'Operator rejected a simulated action',
              'TICKET_RESOLVED':'Operator review completed', 'APPROVALS_REVIEWED':'Approvals reviewed',
              'STATUS_UPDATED':'Operator updated the status', 'DRIVER_REPLY':'Operator response',
              'DRIVER_FEEDBACK':'Feedback recorded', 'DRIVER_REOPENED':'Reopened for review',
              'SUPPORT_REVIEW':'Human review requested'}
    events = []
    for event in ticket['audit_logs']:
        key = event['event_type']
        if key in titles:
            body = event['details'] if key == 'DRIVER_REPLY' else ''
            if key == 'STATUS_UPDATED':
                for state in ('Open','In Review','Pending Approval','Escalated','Resolved','Closed'):
                    if event['details'] == f"Operator updated ticket status to '{state}'.":
                        body = state
            events.append((event['created_at'],titles[key],body))
    return events
