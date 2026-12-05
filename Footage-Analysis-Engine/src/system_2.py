from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


DEFAULT_THRESHOLD = 0.363
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class YuNetSFaceRecognizer:
    """Face detector (YuNet) + face embedding matcher (SFace)."""

    def __init__(
        self,
        detector_path: str | Path,
        recognizer_path: str | Path,
        score_threshold: float = 0.7,
        recognition_threshold: float = DEFAULT_THRESHOLD,
        input_size: tuple[int, int] = (320, 320),
    ) -> None:
        if not math.isfinite(score_threshold) or not (0.0 <= score_threshold <= 1.0):
            raise ValueError("score_threshold must be a finite float in [0.0, 1.0]")
        if not math.isfinite(recognition_threshold):
            raise ValueError("recognition_threshold must be a finite float")
        if (
            len(input_size) != 2
            or int(input_size[0]) <= 0
            or int(input_size[1]) <= 0
        ):
            raise ValueError("input_size must be a pair of positive dimensions")

        det_path = Path(detector_path)
        rec_path = Path(recognizer_path)
        if not det_path.is_file():
            raise FileNotFoundError(f"YuNet model not found: {det_path}")
        if not rec_path.is_file():
            raise FileNotFoundError(f"SFace model not found: {rec_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(det_path),
            "",
            (int(input_size[0]), int(input_size[1])),
            score_threshold=float(score_threshold),
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
        self.recognition_threshold = float(recognition_threshold)
        self.class_names: list[str] = []
        self.known_embeddings: list[np.ndarray] = []

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return []
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return []
        return list(faces)

    def get_embedding(self, frame: np.ndarray, face: Sequence[float] | np.ndarray) -> np.ndarray:
        face_arr = np.ascontiguousarray(np.asarray(face, dtype=np.float32).reshape(-1))
        aligned = self.recognizer.alignCrop(frame, face_arr)
        embedding = self.recognizer.feature(aligned)
        vec = np.ascontiguousarray(
            np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        )
        if vec.shape[1] == 0 or not np.isfinite(vec).all():
            raise ValueError("SFace produced an invalid or non-finite embedding")
        return vec

    def load_enrollments(self, faces_dir: str | Path) -> tuple[list[str], int]:
        folder = Path(faces_dir)
        if not folder.is_dir():
            raise FileNotFoundError(f"Enrollment folder not found: {folder}")

        names: list[str] = []
        embeddings: list[np.ndarray] = []

        image_paths = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )

        for img_path in image_paths:
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"Skipping unreadable image: {img_path.name}")
                continue

            faces = self.detect(image)
            if len(faces) != 1:
                print(f"Skipping {img_path.name}: expected 1 face, found {len(faces)}")
                continue

            try:
                emb = self.get_embedding(image, faces[0])
            except (cv2.error, ValueError) as exc:
                print(f"Skipping {img_path.name}: alignment/feature error ({exc})")
                continue

            clean_name = img_path.stem.strip().upper()
            if not clean_name:
                print(f"Skipping {img_path.name}: empty stem name")
                continue

            names.append(clean_name)
            embeddings.append(emb)

        if not embeddings:
            raise RuntimeError(f"No valid enrollment images found in {folder}")

        self.class_names = names
        self.known_embeddings = embeddings
        return list(self.class_names), len(self.known_embeddings)

    def match(self, frame: np.ndarray, face: Sequence[float] | np.ndarray) -> tuple[str, float]:
        if not self.known_embeddings:
            return "UNKNOWN", -1.0

        try:
            curr_emb = self.get_embedding(frame, face)
        except (cv2.error, ValueError):
            return "UNKNOWN", -1.0

        best_score = -1.0
        best_index = -1

        for idx, known_emb in enumerate(self.known_embeddings):
            known_2d = np.ascontiguousarray(
                np.asarray(known_emb, dtype=np.float32).reshape(1, -1)
            )
            if curr_emb.shape != known_2d.shape:
                raise ValueError("Current and enrollment embedding dimensions do not match")

            score = float(
                self.recognizer.match(
                    curr_emb, known_2d, cv2.FaceRecognizerSF_FR_COSINE
                )
            )
            if math.isfinite(score) and score > best_score:
                best_score = score
                best_index = idx

        if best_index < 0 or best_score < self.recognition_threshold:
            return "UNKNOWN", best_score

        return self.class_names[best_index], best_score