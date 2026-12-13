"""Production WSGI entry point for ChargePilot (Waitress on Windows / Gunicorn on Linux)."""

from waitress import serve

from app import create_app
from config import Config

application = create_app()

if __name__ == "__main__":
    serve(
        application,
        host=Config.WSGI_HOST,
        port=Config.PORT,
        threads=Config.WSGI_THREADS,
    )
