import os
from dotenv import load_dotenv
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv()

def _get_env(key: str, default: str) -> str:
    value = os.getenv(key)
    if value is None:
        return default
    cleaned = value.strip()
    return cleaned if cleaned else default


def _get_float(key: str, default: float) -> float:
    raw = _get_env(key, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int(key: str, default: int) -> int:
    raw = _get_env(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default

def _get_bool(key: str, default: bool) -> bool:
    raw = _get_env(key, str(default))
    try:
        if raw.lower() in ("true", "1", "yes"):
            return True
        elif raw.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"Invalid boolean value: {raw}")
    except Exception:
        return default


def _resolve_path(raw_path: str, base_dir: Path = PROJECT_ROOT) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path).resolve()


@dataclass(frozen=True)
class Config:
    #application settings
    app_name: str = _get_env("APP_NAME", "session-stagging-service")
    app_host: str = _get_env("APP_HOST", "0.0.0.0")
    app_port: int = _get_int("APP_PORT", 8000)
    app_debug: bool = _get_bool("APP_DEBUG", False)
    app_reload: bool = _get_bool("APP_RELOAD", False)
    
    #database & disk settings
    db_url: str = _get_env("DB_URL", "sqlite:///../database/meta-data.db")
    storage_dir: str = _get_env("STORAGE_DIR", "../footage-storage")

    # video stream settings
    # stream_id: str = _get_env("STREAM_ID", "")
    # platform: str = _get_env("PLATFORM", "")
    # source: str = _get_env("SOURCE", "")
    segment_seconds: float = _get_float("SEGMENT_SECONDS", 60.0)
    fourcc: str = _get_env("FOURCC", "H264")
    ext: str = _get_env("EXT", "mp4")
    reconnect_delay: float = _get_float("RECONNECT_DELAY", 5.0)
    reconnect_retries_max: float = _get_float("MAX_RETRIES", 6)
    fallback_fps: float = _get_float("FALLBACK_FPS", 30.0)
    log_level: str = _get_env("LOG_LEVEL", "INFO")

    # cron job settings
    cron_interval_seconds: int = _get_int("CRON_INTERVAL_SECONDS", 60)
    stream_name: str = _get_env("REDIS_STREAM_NAME","recorded:session:stream")


config = Config()