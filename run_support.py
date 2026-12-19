"""Local-only launch with a per-install secret and a separate readiness monitor."""
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path


def main():
    os.chdir(Path(__file__).resolve().parent)
    env = Path('.env')
    if not env.exists():
        with env.open('x', encoding='utf-8') as out:
            out.write('SECRET_KEY=' + secrets.token_urlsafe(48) + '\n')
    from app import create_app
    from config import Config
    from database import get_connection
    from waitress import create_server
    from contextlib import closing
    app = create_app()
    with closing(get_connection()) as db:
        has_admin = db.execute("SELECT 1 FROM operators WHERE role='Admin' LIMIT 1").fetchone()
    server = create_server(app, host='127.0.0.1', port=Config.PORT, threads=Config.WSGI_THREADS)
    base = f'http://127.0.0.1:{Config.PORT}'
    url = base + ('/support' if has_admin else '/setup-admin')
    print(f'Open {url} then visit {base}/support. Stop with Ctrl+C.', flush=True)
    independent = '--independent-monitor' in sys.argv
    monitor = None
    if independent:
        print('Using the separate Start-Monitor.cmd window. Keep that window running.', flush=True)
    else:
        monitor = subprocess.Popen([sys.executable, 'monitor_support.py'])
    threading.Timer(1.5, webbrowser.open, args=[url]).start()
    try:
        server.run()
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait()


if __name__ == '__main__':
    main()
