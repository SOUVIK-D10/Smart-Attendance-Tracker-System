from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from uniface.spoofing import MiniFASNet

from config import (
    DETECTOR_MODEL_PATH,
    LEGACY_FACES_DIR,
    RECOGNIZER_MODEL_PATH,
)

TRAIN_IMG_DIR = LEGACY_FACES_DIR

SPOOF_CONFIDENCE = 0.75
RECOGNITION_THRESHOLD = 0.363
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def get_embedding(frame: np.ndarray, face, recognizer) -> np.ndarray:
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    vec = np.ascontiguousarray(np.asarray(embedding, dtype=np.float32).reshape(1, -1))
    if vec.shape[1] == 0 or not np.isfinite(vec).all():
        raise ValueError("SFace produced an invalid or non-finite embedding")
    return vec


def load_enrollments(
    detector, recognizer, faces_dir: Path
) -> tuple[list[str], list[np.ndarray]]:
    if not faces_dir.is_dir():
        raise FileNotFoundError(f"Enrollment folder not found: {faces_dir}")

    class_names: list[str] = []
    known_embeddings: list[np.ndarray] = []

    for img_path in sorted(faces_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
            continue

        img = cv.imread(str(img_path))
        if img is None:
            print(f"Skipping unreadable image: {img_path.name}")
            continue

        h, w = img.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)

        if faces is None or len(faces) == 0:
            print(f"No face found in {img_path.name}")
            continue

        try:
            embedding = get_embedding(img, faces[0], recognizer)
        except (cv.error, ValueError) as exc:
            print(f"Skipping {img_path.name}: alignment/feature error ({exc})")
            continue

        clean_name = img_path.stem.strip()
        if not clean_name:
            print(f"Skipping {img_path.name}: empty filename stem")
            continue

        known_embeddings.append(embedding)
        class_names.append(clean_name)

    if not known_embeddings:
        raise RuntimeError(f"No valid enrollment faces found in {faces_dir}")

    return class_names, known_embeddings


def match_embedding(
    embedding: np.ndarray,
    known_embeddings: list[np.ndarray],
    class_names: list[str],
    recognizer,
) -> tuple[str, float]:
    best_index = -1
    best_score = -1.0

    for i, known_emb in enumerate(known_embeddings):
        known_2d = np.ascontiguousarray(
            np.asarray(known_emb, dtype=np.float32).reshape(1, -1)
        )
        if embedding.shape != known_2d.shape:
            raise ValueError("Current and enrollment embedding dimensions do not match")

        score = float(
            recognizer.match(embedding, known_2d, cv.FaceRecognizerSF_FR_COSINE)
        )
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_index = i

    if best_index < 0 or best_score < RECOGNITION_THRESHOLD:
        return "Unknown", max(best_score, 0.0)
    return class_names[best_index], best_score


def main() -> int:
    for model_path in (DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required face model not found: {model_path}")

    detector = cv.FaceDetectorYN.create(
        str(DETECTOR_MODEL_PATH), "", (360, 360), score_threshold=0.8
    )
    recognizer = cv.FaceRecognizerSF.create(str(RECOGNIZER_MODEL_PATH), "")
    spoofer = MiniFASNet()

    class_names, known_embeddings = load_enrollments(detector, recognizer, TRAIN_IMG_DIR)
    print(f"Enrolled students : {class_names}")

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Couldn't open the camera")

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                raise RuntimeError("Failed to read frame from camera.")

            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)

            if faces is not None:
                for face in faces:
                    x, y, box_w, box_h = face[:4].astype(int)
                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(w, x + box_w)
                    y2 = min(h, y + box_h)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
                    result = spoofer.predict(frame, bbox)
                    if result.is_real and result.confidence > SPOOF_CONFIDENCE:
                        try:
                            embedding = get_embedding(frame, face, recognizer)
                        except (cv.error, ValueError):
                            color = (0, 200, 255)
                            label = "Unknown (0.00)"
                        else:
                            name, match_score = match_embedding(
                                embedding, known_embeddings, class_names, recognizer
                            )
                            color = (
                                (0, 255, 0) if name != "Unknown" else (0, 200, 255)
                            )
                            label = f"{name} ({match_score:.2f})"
                    else:
                        color = (0, 0, 255)
                        label = f"SPOOF ({result.confidence:.2f})"

                    cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

            cv.imshow("Frame", frame)
            if (cv.waitKey(1) & 0xFF) == ord("x"):
                break
    except KeyboardInterrupt:
        print("Exiting attendance system.")
    finally:
        cap.release()
        cv.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)