from typing import Any
import numpy as np
from deepface import DeepFace
from app.config import settings


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _extract_embeddings(reps: Any) -> list[np.ndarray]:
    if not isinstance(reps, list) or not reps:
        return []
    records: list[Any] = reps[0] if isinstance(reps[0], list) else reps
    vectors: list[np.ndarray] = []
    for rec in records:
        if isinstance(rec, dict) and "embedding" in rec:
            vec = np.array(rec["embedding"], dtype=np.float32)
            vectors.append(_normalize(vec))
    return vectors


def load_roster() -> dict[str, list[np.ndarray]]:
    """Loads embeddings from data/embeddings/<student_id>.npy and/or <student_id>/ image folders."""
    roster: dict[str, list[np.ndarray]] = {}
    if not settings.EMBEDDINGS_DIR.exists():
        return roster

    for npy_path in sorted(settings.EMBEDDINGS_DIR.glob("*.npy")):
        arr = np.load(npy_path)
        rows = (
            [_normalize(arr.astype(np.float32))]
            if arr.ndim == 1
            else [_normalize(r.astype(np.float32)) for r in arr]
        )
        if rows:
            roster[npy_path.stem] = rows

    for student_dir in sorted(settings.EMBEDDINGS_DIR.iterdir()):
        if not student_dir.is_dir():
            continue
        vectors: list[np.ndarray] = list(roster.get(student_dir.name, []))
        for img_path in sorted(student_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            reps = DeepFace.represent(
                img_path=str(img_path),
                model_name=settings.MODEL_NAME,
                detector_backend=settings.DETECTOR_BACKEND,
                enforce_detection=True,
                anti_spoofing=False,
            )
            vectors.extend(_extract_embeddings(reps))
        if vectors:
            roster[student_dir.name] = vectors

    return roster