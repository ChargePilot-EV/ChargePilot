"""Run alongside the local server. Records one readiness sample per minute."""
import time
import urllib.request
from contextlib import closing
from config import Config
from database import get_connection, init_db


def sample(path, port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{int(port)}/readyz', timeout=5) as response:
            ok = response.status == 200
    except OSError:
        ok = False
    with closing(get_connection(path)) as db, db:
        db.execute("INSERT OR REPLACE INTO service_checks VALUES(strftime('%Y-%m-%d %H:%M:00','now'),?)", (ok,))
        db.execute("DELETE FROM service_checks WHERE checked_at < datetime('now','-7 days')")
    return ok


if __name__ == '__main__':
    init_db()
    while True:
        print("Ready" if sample(Config.DATABASE_PATH, Config.PORT) else "Unavailable", flush=True)
        time.sleep(60)
