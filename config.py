"""Central configuration for ChargePilot EV Ticket Resolution Agent."""

import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Application configuration loaded from environment variables with sensible defaults."""

    SECRET_KEY = os.getenv("SECRET_KEY", "chargepilot-dev-secret-change-in-production")
    DATABASE_PATH = os.path.join(
        BASE_DIR, os.getenv("DATABASE_PATH", os.path.join("instance", "chargepilot.db"))
    )
    MODEL_PATH = os.path.join(
        BASE_DIR, os.getenv("MODEL_PATH", os.path.join("models", "ticket_classifier.joblib"))
    )
    KWH_MODEL_PATH = os.path.join(
        BASE_DIR, os.getenv("KWH_MODEL_PATH", os.path.join("models", "kwh_predictor.joblib"))
    )
    KWH_METRICS_PATH = os.path.join(
        BASE_DIR, os.getenv("KWH_METRICS_PATH", os.path.join("models", "model_metrics.json"))
    )
    TRAINING_DATA_PATH = os.path.join(BASE_DIR, "data", "ev_tickets_training.csv")
    KB_PATH = os.path.join(BASE_DIR, "data", "ev_knowledge_base.json")
    OCPP_LOGS_PATH = os.path.join(BASE_DIR, "data", "mock_ocpp_logs.json")
    SESSIONS_PATH = os.path.join(BASE_DIR, "data", "mock_sessions.json")
    PAYMENTS_PATH = os.path.join(BASE_DIR, "data", "mock_payments.json")
    ACN_SAMPLE_PATH = os.path.join(BASE_DIR, "data", "acn_sessions_sample.json")

    ESCALATION_CONFIDENCE_THRESHOLD = float(
        os.getenv("ESCALATION_CONFIDENCE_THRESHOLD", "0.55")
    )
    CLASSIFIER_HIGH_CONFIDENCE_THRESHOLD = float(
        os.getenv("CLASSIFIER_HIGH_CONFIDENCE_THRESHOLD", "0.55")
    )
    CLASSIFIER_MEDIUM_CONFIDENCE_THRESHOLD = float(
        os.getenv("CLASSIFIER_MEDIUM_CONFIDENCE_THRESHOLD", "0.35")
    )
    CLASSIFIER_MARGIN_THRESHOLD = float(
        os.getenv("CLASSIFIER_MARGIN_THRESHOLD", "0.08")
    )
    PORT = int(os.getenv("PORT", "5000"))
    DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", str(50 * 1024 * 1024)))

    # Authentication, Session Security & CSRF
    AUTH_ENABLED = os.getenv("AUTH_ENABLED", "1") == "1"
    WTF_CSRF_ENABLED = os.getenv("WTF_CSRF_ENABLED", "1") == "1"
    WTF_CSRF_TIME_LIMIT = int(os.getenv("WTF_CSRF_TIME_LIMIT", "3600"))
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = timedelta(
        minutes=int(os.getenv("SESSION_LIFETIME_MINUTES", "60"))
    )
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS = int(os.getenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", "5"))
    LOGIN_RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("LOGIN_RATE_LIMIT_WINDOW_SECONDS", "300"))

    # JWT REST API (disabled until JWT_SECRET_KEY has 32+ characters)
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
    JWT_ACCESS_SECONDS = int(os.getenv("JWT_ACCESS_SECONDS", "900"))
    JWT_REFRESH_SECONDS = int(os.getenv("JWT_REFRESH_SECONDS", str(7 * 24 * 3600)))

    # Phase G: WSGI, Optional Redis, Reverse Proxy, CSP, HSTS & Provider Mode
    WSGI_HOST = os.getenv("WSGI_HOST", "127.0.0.1")
    WSGI_THREADS = int(os.getenv("WSGI_THREADS", "4"))
    REDIS_URL = (os.getenv("REDIS_URL") or "").strip()
    REDIS_TIMEOUT_SECONDS = float(os.getenv("REDIS_TIMEOUT_SECONDS", "1.5"))
    TRUST_PROXY_COUNT = int(os.getenv("TRUST_PROXY_COUNT", "0"))
    CSP_ENABLED = os.getenv("CSP_ENABLED", "1") == "1"
    HSTS_ENABLED = os.getenv("HSTS_ENABLED", "0") == "1"
    PRODUCTION_STRICT = os.getenv("FLASK_ENV", "").strip().lower() == "production" or os.getenv("PRODUCTION_STRICT", "0") == "1"
    ALLOW_WEB_ADMIN_SETUP = os.getenv("ALLOW_WEB_ADMIN_SETUP", "1") == "1"
    DEMO_SEED_ACN_SAMPLE = os.getenv("DEMO_SEED_ACN_SAMPLE", "0") == "1"
    DIAGNOSTIC_PROVIDER_MODE = (os.getenv("DIAGNOSTIC_PROVIDER_MODE") or "simulated").strip().lower()
    JIRA_ENABLED = os.getenv("JIRA_ENABLED", "0") == "1"
    JIRA_SITE_URL = (
        os.getenv("JIRA_SITE_URL", "https://snehapriyachavan.atlassian.net")
        .strip()
        .rstrip("/")
    )
    JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "CHAR").strip()
    JIRA_EMAIL = (os.getenv("JIRA_EMAIL") or "").strip()
    JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN") or ""
    JIRA_CLOUD_ID = (os.getenv("JIRA_CLOUD_ID") or "").strip()
    JIRA_ISSUE_TYPE = (os.getenv("JIRA_ISSUE_TYPE") or "Task").strip()
    JIRA_TIMEOUT_SECONDS = float(os.getenv("JIRA_TIMEOUT_SECONDS", "10"))

    CATEGORIES = [
        "Payment Failure",
        "Charging Session Failure",
        "Charger Offline",
        "Connector or Charging Failure",
        "Slow Charging",
        "Energy Mismatch",
        "Refund Request",
        "Authentication Failure",
        "General EV Support",
    ]
