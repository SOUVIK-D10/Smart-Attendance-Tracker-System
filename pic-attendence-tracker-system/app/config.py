from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    DEBUG_ANNOTATE: bool = True
    CAMERA_SOURCE: int | str = 0
    CAPTURE_INTERVAL_SEC: int = 1           # 1 frame per minute
    MODEL_NAME: str = "SFace"               # ONNX-compatible with Python 3.14 stack
    DETECTOR_BACKEND: str = "opencv"        # Fast default; switch to 'retinaface' if installed
    DISTANCE_METRIC: str = "cosine"         # (DeepFace supports both) "cosine" or "euclidean"                                                    
    DISTANCE_THRESHOLD: float = 0.55        # Tune empirically per model/lighting
    ANTI_SPOOFING: bool = False             # Off for TF-free Option 1; use liveness.py instead
    PRESENCE_RATIO_PRESENT: float = 0.40
    PRESENCE_RATIO_LATE: float = 0.20
    EMBEDDINGS_DIR: Path = BASE_DIR / "data" / "embeddings"
    LOGS_DIR: Path = BASE_DIR / "data" / "logs"


settings = Settings()