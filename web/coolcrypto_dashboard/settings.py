from __future__ import annotations

import os
import sys
from pathlib import Path
from django.utils.translation import gettext_lazy as _

from corsheaders.defaults import default_headers

from services.env_loader import EnvLoader, is_test_env
from dotenv import load_dotenv


TESTING = is_test_env()

if TESTING:
    os.environ.setdefault("DJANGO_DB_VENDOR", "sqlite")
    os.environ.setdefault("TRADING_DB_VENDOR", "sqlite")
    os.environ.setdefault("ALLOW_SQLITE_FALLBACK", "1")
    os.environ.setdefault("SECURE_ENV_HYDRATED", "1")

EnvLoader.load()

def _split_env_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _unique(seq: list[str]) -> list[str]:
    seen = set()
    deduped = []
    for item in seq:
        if item and item not in seen:
            deduped.append(item)
            seen.add(item)
    return deduped


BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent

postgres_env = REPO_ROOT / ".env.postgres"
if postgres_env.exists():
    load_dotenv(postgres_env, override=False)

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "change-me-in-production")
DEBUG = False
debug_env = os.getenv("DJANGO_DEBUG")
if debug_env is None:
    debug_env = "0"
DEBUG = str(debug_env).lower() in {"1", "true", "yes", "on"}

allowed_hosts_env = _split_env_list(os.getenv("DJANGO_ALLOWED_HOSTS"))
default_allowed_host = os.getenv("DJANGO_ALLOWED_HOST", "localhost")
ALLOWED_HOSTS = _unique(
    [
        "127.0.0.1",
        "localhost",
        default_allowed_host,
        "testserver",
        *allowed_hosts_env,
    ]
)

csrf_trusted_env = _split_env_list(os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS"))
single_csrf_origin = os.getenv("DJANGO_CSRF_TRUSTED_ORIGIN")
if single_csrf_origin:
    csrf_trusted_env.append(single_csrf_origin.strip())

_base_csrf_trusted = [
    "http://127.0.0.1",
    "http://localhost",
    "https://127.0.0.1",
    "https://localhost",
]
_csrf_from_hosts: list[str] = []
for host in ALLOWED_HOSTS:
    if not host:
        continue
    if host.startswith(("http://", "https://")):
        _csrf_from_hosts.append(host)
        continue
    _csrf_from_hosts.append(f"http://{host}")
    _csrf_from_hosts.append(f"https://{host}")

CSRF_TRUSTED_ORIGINS = _unique(_base_csrf_trusted + csrf_trusted_env + _csrf_from_hosts)
SECURE_SSL_REDIRECT = True
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
if TESTING:
    SECURE_SSL_REDIRECT = False
    SESSION_COOKIE_SECURE = False
    CSRF_COOKIE_SECURE = False
else:
    SECURE_SSL_REDIRECT = os.getenv("DJANGO_SECURE_SSL_REDIRECT", "1").lower() in {"1", "true", "yes", "on"}
    if DEBUG:
        SECURE_SSL_REDIRECT = os.getenv("DJANGO_SECURE_SSL_REDIRECT", "0").lower() in {"1", "true", "yes", "on"}
    SESSION_COOKIE_SECURE = os.getenv("DJANGO_SESSION_COOKIE_SECURE", "1").lower() in {"1", "true", "yes", "on"}
    CSRF_COOKIE_SECURE = os.getenv("DJANGO_CSRF_COOKIE_SECURE", "1").lower() in {"1", "true", "yes", "on"}

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.humanize",
    "corsheaders",
    "rest_framework",
    "channels",
    "core.apps.CoreConfig",
    "streams.apps.StreamsConfig",
    "telemetry.apps.TelemetryConfig",
    "opsconsole.apps.OpsConsoleConfig",
    "discovery.apps.DiscoveryConfig",
    "lab.apps.LabConfig",
    "datalab.apps.DatalabConfig",
    "guardianpanel.apps.GuardianPanelConfig",
    "cronpanel.apps.CronPanelConfig",
    "securevault.apps.SecureVaultConfig",
    "walletpanel.apps.WalletPanelConfig",
    "addressbook.apps.AddressbookConfig",
    "integrations.apps.IntegrationsConfig",
    "branddozer.apps.BranddozerConfig",
    "u53rxr080t.apps.U53rxr080tConfig",
    "investigations.apps.InvestigationsConfig",
    "delegation.apps.DelegationConfig",
    "wizard_chat.apps.WizardChatConfig",
    "modelcontrol.apps.ModelControlConfig",
    "tradingagent.apps.TradingAgentConfig",
    "edgeforge.apps.EdgeforgeConfig",
    "agentresearch.apps.AgentResearchConfig",
    "payouts.apps.PayoutsConfig",
]

MIDDLEWARE = [
    "core.middleware.DynamicOriginMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.locale.LocaleMiddleware",
    "django.middleware.common.CommonMiddleware",
    "core.middleware.LocalBridgeCsrfBypassMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "core.middleware.LocalBridgeUserMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "core.middleware.ApiSlashFallbackMiddleware",
    "core.middleware.ApiEventLogMiddleware",
]

ROOT_URLCONF = "coolcrypto_dashboard.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "coolcrypto_dashboard.wsgi.application"
ASGI_APPLICATION = "coolcrypto_dashboard.asgi.application"

prefer_sqlite = (os.getenv("DJANGO_PREFER_SQLITE_FALLBACK") or "0").lower() in {"1", "true", "yes", "on"}
db_vendor_env = os.getenv("DJANGO_DB_VENDOR")
if prefer_sqlite and not db_vendor_env:
    db_vendor_env = "sqlite"
    os.environ.setdefault("DJANGO_DB_VENDOR", "sqlite")

DB_VENDOR = (db_vendor_env or "postgres").lower()
if TESTING:
    DB_VENDOR = "sqlite"
if DB_VENDOR == "postgres":
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.getenv("POSTGRES_DB", "coolcrypto"),
            "USER": os.getenv("POSTGRES_USER", "postgres"),
            "PASSWORD": os.getenv("POSTGRES_PASSWORD", "postgres"),
            "HOST": os.getenv("POSTGRES_HOST", "127.0.0.1"),
            "PORT": os.getenv("POSTGRES_PORT", "5432"),
            "OPTIONS": {
                "sslmode": os.getenv("POSTGRES_SSLMODE", "prefer"),
            },
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": str(
                Path(os.getenv("DJANGO_SQLITE_PATH", REPO_ROOT / "storage" / "trading_cache.db")).resolve()
            ),
            "OPTIONS": {
                "timeout": 30,
                # BEGIN IMMEDIATE prevents SQLITE_BUSY_SNAPSHOT instant failures when
                # get_or_create() reads first and then inserts while TradingDatabase
                # (db.py) is concurrently committing to storage/trading_cache.db [75391f05].
                "transaction_mode": "IMMEDIATE",
                "init_command": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=30000;",
            },
        }
    }

if TESTING:
    # Use an in-memory SQLite database for tests to avoid needing Postgres privileges.
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": ":memory:",
        }
    }

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]

LANGUAGE_CODE = "en-us"
USE_I18N = True
USE_L10N = True
LOCALE_PATHS = [BASE_DIR / "locale"]

LANGUAGES = [
    ("en", _("English")),
    ("es", _("Spanish")),
    ("fr", _("French")),
    ("de", _("German")),
    ("it", _("Italian")),
    ("pt", _("Portuguese")),
    ("pt-br", _("Portuguese (Brazil)")),
    ("nl", _("Dutch")),
    ("sv", _("Swedish")),
    ("no", _("Norwegian")),
    ("da", _("Danish")),
    ("fi", _("Finnish")),
    ("pl", _("Polish")),
    ("cs", _("Czech")),
    ("sk", _("Slovak")),
    ("hu", _("Hungarian")),
    ("ro", _("Romanian")),
    ("bg", _("Bulgarian")),
    ("el", _("Greek")),
    ("tr", _("Turkish")),
    ("ru", _("Russian")),
    ("uk", _("Ukrainian")),
    ("ar", _("Arabic")),
    ("he", _("Hebrew")),
    ("fa", _("Persian")),
    ("hi", _("Hindi")),
    ("bn", _("Bengali")),
    ("ur", _("Urdu")),
    ("ta", _("Tamil")),
    ("te", _("Telugu")),
    ("mr", _("Marathi")),
    ("gu", _("Gujarati")),
    ("pa", _("Punjabi")),
    ("vi", _("Vietnamese")),
    ("th", _("Thai")),
    ("id", _("Indonesian")),
    ("ms", _("Malay")),
    ("fil", _("Filipino")),
    ("ja", _("Japanese")),
    ("ko", _("Korean")),
    ("zh-hans", _("Chinese (Simplified)")),
    ("zh-hant", _("Chinese (Traditional)")),
]

LANGUAGE_SELECT_OPTIONS = [
    {"code": "en", "label": "English", "native": "English", "flag": "us", "flag_emoji": "🇺🇸"},
    {"code": "es", "label": "Spanish", "native": "Español", "flag": "mx", "flag_emoji": "🇲🇽"},
    {"code": "fr", "label": "French", "native": "Français", "flag": "fr", "flag_emoji": "🇫🇷"},
    {"code": "de", "label": "German", "native": "Deutsch", "flag": "de", "flag_emoji": "🇩🇪"},
    {"code": "it", "label": "Italian", "native": "Italiano", "flag": "it", "flag_emoji": "🇮🇹"},
    {"code": "pt", "label": "Portuguese", "native": "Português", "flag": "br", "flag_emoji": "🇧🇷"},
    {"code": "pt-br", "label": "Portuguese (Brazil)", "native": "Português (Brasil)", "flag": "br", "flag_emoji": "🇧🇷"},
    {"code": "nl", "label": "Dutch", "native": "Nederlands", "flag": "nl", "flag_emoji": "🇳🇱"},
    {"code": "sv", "label": "Swedish", "native": "Svenska", "flag": "se", "flag_emoji": "🇸🇪"},
    {"code": "no", "label": "Norwegian", "native": "Norsk", "flag": "no", "flag_emoji": "🇳🇴"},
    {"code": "da", "label": "Danish", "native": "Dansk", "flag": "dk", "flag_emoji": "🇩🇰"},
    {"code": "fi", "label": "Finnish", "native": "Suomi", "flag": "fi", "flag_emoji": "🇫🇮"},
    {"code": "pl", "label": "Polish", "native": "Polski", "flag": "pl", "flag_emoji": "🇵🇱"},
    {"code": "cs", "label": "Czech", "native": "Čeština", "flag": "cz", "flag_emoji": "🇨🇿"},
    {"code": "sk", "label": "Slovak", "native": "Slovenčina", "flag": "sk", "flag_emoji": "🇸🇰"},
    {"code": "hu", "label": "Hungarian", "native": "Magyar", "flag": "hu", "flag_emoji": "🇭🇺"},
    {"code": "ro", "label": "Romanian", "native": "Română", "flag": "ro", "flag_emoji": "🇷🇴"},
    {"code": "bg", "label": "Bulgarian", "native": "Български", "flag": "bg", "flag_emoji": "🇧🇬"},
    {"code": "el", "label": "Greek", "native": "Ελληνικά", "flag": "gr", "flag_emoji": "🇬🇷"},
    {"code": "tr", "label": "Turkish", "native": "Türkçe", "flag": "tr", "flag_emoji": "🇹🇷"},
    {"code": "ru", "label": "Russian", "native": "Русский", "flag": "ru", "flag_emoji": "🇷🇺"},
    {"code": "uk", "label": "Ukrainian", "native": "Українська", "flag": "ua", "flag_emoji": "🇺🇦"},
    {"code": "ar", "label": "Arabic", "native": "العربية", "flag": "eg", "flag_emoji": "🇪🇬"},
    {"code": "he", "label": "Hebrew", "native": "עברית", "flag": "il", "flag_emoji": "🇮🇱"},
    {"code": "fa", "label": "Persian", "native": "فارسی", "flag": "ir", "flag_emoji": "🇮🇷"},
    {"code": "hi", "label": "Hindi", "native": "हिन्दी", "flag": "in", "flag_emoji": "🇮🇳"},
    {"code": "bn", "label": "Bengali", "native": "বাংলা", "flag": "bd", "flag_emoji": "🇧🇩"},
    {"code": "ur", "label": "Urdu", "native": "اردو", "flag": "pk", "flag_emoji": "🇵🇰"},
    {"code": "ta", "label": "Tamil", "native": "தமிழ்", "flag": "in", "flag_emoji": "🇮🇳"},
    {"code": "te", "label": "Telugu", "native": "తెలుగు", "flag": "in", "flag_emoji": "🇮🇳"},
    {"code": "mr", "label": "Marathi", "native": "मराठी", "flag": "in", "flag_emoji": "🇮🇳"},
    {"code": "gu", "label": "Gujarati", "native": "ગુજરાતી", "flag": "in", "flag_emoji": "🇮🇳"},
    {"code": "pa", "label": "Punjabi", "native": "ਪੰਜਾਬੀ", "flag": "pk", "flag_emoji": "🇵🇰"},
    {"code": "vi", "label": "Vietnamese", "native": "Tiếng Việt", "flag": "vn", "flag_emoji": "🇻🇳"},
    {"code": "th", "label": "Thai", "native": "ไทย", "flag": "th", "flag_emoji": "🇹🇭"},
    {"code": "id", "label": "Indonesian", "native": "Bahasa Indonesia", "flag": "id", "flag_emoji": "🇮🇩"},
    {"code": "ms", "label": "Malay", "native": "Bahasa Melayu", "flag": "my", "flag_emoji": "🇲🇾"},
    {"code": "fil", "label": "Filipino", "native": "Filipino", "flag": "ph", "flag_emoji": "🇵🇭"},
    {"code": "ja", "label": "Japanese", "native": "日本語", "flag": "jp", "flag_emoji": "🇯🇵"},
    {"code": "ko", "label": "Korean", "native": "한국어", "flag": "kr", "flag_emoji": "🇰🇷"},
    {"code": "zh-hans", "label": "Chinese (Simplified)", "native": "简体中文", "flag": "cn", "flag_emoji": "🇨🇳"},
    {"code": "zh-hant", "label": "Chinese (Traditional)", "native": "繁體中文", "flag": "tw", "flag_emoji": "🇹🇼"},
]
TIME_ZONE = os.getenv("DJANGO_TIME_ZONE", "UTC")
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "collected_static"
MEDIA_URL = "/media/"
MEDIA_ROOT = REPO_ROOT / "storage" / "media"
GRAPH_DB_VENDOR = os.getenv("GRAPH_DB_VENDOR", "kuzu")
GRAPH_DB_DIR = Path(os.getenv("GRAPH_DB_DIR", REPO_ROOT / "storage" / "graph" / "kuzu")).resolve()

STATICFILES_DIRS = [
    BASE_DIR / "static",
    BASE_DIR / "frontend" / "dist",
]

_DEBUG_MODE = os.getenv("DJANGO_DEBUG", "0") == "1"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {
        "BACKEND": (
            "django.contrib.staticfiles.storage.StaticFilesStorage"
            if _DEBUG_MODE
            else "whitenoise.storage.CompressedManifestStaticFilesStorage"
        ),
    },
}

# In DEBUG, fall back to STATICFILES_DIRS so we don't require collectstatic.
WHITENOISE_USE_FINDERS = _DEBUG_MODE
WHITENOISE_MIMETYPES = {
    ".webmanifest": "application/manifest+json",
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
    "DEFAULT_PARSER_CLASSES": [
        "rest_framework.parsers.JSONParser",
        "rest_framework.parsers.FormParser",
        "rest_framework.parsers.MultiPartParser",
    ],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticatedOrReadOnly",
    ],
}

CORS_ALLOW_ALL_ORIGINS = True
CORS_ALLOWED_ORIGINS: list[str] = []
CORS_ALLOW_CREDENTIALS = True
CORS_ALLOW_HEADERS = list(default_headers) + ["X-CSRFToken", "x-csrftoken", "Authorization"]
CORS_ALLOWED_ORIGIN_REGEXES = [r"^https?://.*$", r"^http://.*$"]

CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels.layers.InMemoryChannelLayer",
    }
}

USE_X_FORWARDED_HOST = True
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "INFO" if DEBUG else "WARNING",
    },
}
