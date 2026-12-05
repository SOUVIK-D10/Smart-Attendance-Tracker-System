from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_embeddings(path: Path) -> tuple[list[str], list[np.ndarray]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Embedding archive not found: {path}. "
            "Run `python src\\create_embeddings.py` or enroll a person first."
        )

    with np.load(path, allow_pickle=False) as archive:
        required = {"embeddings", "student_ids", "image_names"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"Embedding archive is missing arrays: {', '.join(sorted(missing))}"
            )

        embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        student_ids = np.asarray(archive["student_ids"], dtype=str)
        image_names = np.asarray(archive["image_names"], dtype=str)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("Embedding archive must contain a non-empty 2D embeddings array")
    if student_ids.ndim != 1 or len(student_ids) != len(embeddings):
        raise ValueError("Embedding archive student_ids do not match embeddings")
    if image_names.ndim != 1 or len(image_names) != len(embeddings):
        raise ValueError("Embedding archive image_names do not match embeddings")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding archive contains non-finite embedding values")
    if any(not student_id.strip() for student_id in student_ids):
        raise ValueError("Embedding archive contains an empty student ID")

    clean_ids = [student_id.strip() for student_id in student_ids]
    feature_rows = [
        np.ascontiguousarray(row.reshape(1, -1), dtype=np.float32)
        for row in embeddings
    ]
    return clean_ids, feature_rows


def match_embedding(
    embedding: np.ndarray,
    student_ids: list[str],
    known_embeddings: list[np.ndarray],
    recognizer,
    threshold: float,
) -> tuple[str, float]:
    if not student_ids or len(student_ids) != len(known_embeddings):
        raise ValueError("Student IDs and known embeddings must be non-empty and aligned")

    current_embedding = np.ascontiguousarray(
        np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    )
    if current_embedding.shape[1] == 0 or not np.isfinite(current_embedding).all():
        raise ValueError("Current embedding must be a non-empty finite vector")

    scores: list[float] = []
    for known_embedding in known_embeddings:
        known = np.ascontiguousarray(
            np.asarray(known_embedding, dtype=np.float32).reshape(1, -1)
        )
        if current_embedding.shape != known.shape:
            raise ValueError("Current and enrollment embedding dimensions do not match")
        score = float(
            recognizer.match(
                current_embedding,
                known,
                cv2.FaceRecognizerSF_FR_COSINE,
            )
        )
        scores.append(score)

    best_index = int(np.argmax(scores))
    best_score = scores[best_index]
    if not np.isfinite(best_score) or best_score < threshold:
        return "UNKNOWN", best_score if np.isfinite(best_score) else 0.0
    return student_ids[best_index], best_score