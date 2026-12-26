"""Runtime configuration, read once from the environment (and `.env` locally)."""

import logging
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("twiggy.config")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STATIC_DIR = ROOT / "static"


def _jwt_secret() -> str:
    """Return the configured secret, or a random one (never a guessable default)."""
    secret = os.getenv("JWT_SECRET", "")
    if secret and secret != "your_jwt_secret_here":
        return secret
    log.warning("JWT_SECRET is not set: using a random one, tokens will not survive a restart")
    return secrets.token_urlsafe(48)


JWT_SECRET = _jwt_secret()
JWT_ALGORITHM = "HS256"
JWT_TTL_HOURS = 24

DATABASE_PATH = os.getenv("DATABASE_URL", "sqlite:///./twiggy.db").removeprefix("sqlite:///")

CONFIRMATION_TTL_MINUTES = 10
HIGH_VALUE_LIMIT = 2000
DEFAULT_BUDGET = 500
DELIVERY_SPEED_KMPH = 30
MAX_QUANTITY = 50
GROUP_TTL_HOURS = 6
MAX_GROUP_MEMBERS = 20

# 1.0 is the real schedule; larger values make the order simulator run faster.
SIMULATOR_SPEED = float(os.getenv("SIMULATOR_SPEED", "1"))

CITY_COORDS: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Pune": (18.5204, 73.8567),
}
