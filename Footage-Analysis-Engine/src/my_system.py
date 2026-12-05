from __future__ import annotations

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from config import (
    DETECTOR_MODEL_PATH,
    LEGACY_FACES_DIR,
    RECOGNIZER_MODEL_PATH,
)

FRIENDS_DIR = LEGACY_FACES_DIR
RECOGNITION_THRESHOLD = 0.363
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def get_embedding(frame: np.ndarray, face, recognizer) -> np.ndarray:
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return np.ascontiguousarray(np.asarray(embedding, dtype=np.float32).reshape(1, -1))


def load_known_faces(
    detector, recognizer, faces_dir: Path
) -> tuple[list[str], list[np.ndarray]]:
    if not faces_dir.is_dir():
        raise FileNotFoundError(f"Enrollment folder not found: {faces_dir}")

    known_embeddings: list[np.ndarray] = []
    persons: list[str] = []

    for file_path in sorted(faces_dir.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_EXTS:
            continue

        image = cv.imread(str(file_path))
        if image is None:
            print(f"Skipping unreadable image: {file_path.name}")
            continue

        h, w = image.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(image)

        if faces is None or len(faces) == 0:
            print(f"No face detected in {file_path.name}")
            continue

        known_embeddings.append(get_embedding(image, faces[0], recognizer))
        persons.append(file_path.stem)

    if not known_embeddings:
        raise RuntimeError(f"No valid training faces found in {faces_dir}")

    return persons, known_embeddings


def main() -> int:
    for model_path in (DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required face model not found: {model_path}")

    detector = cv.FaceDetectorYN.create(
        str(DETECTOR_MODEL_PATH), "", (360, 360), score_threshold=0.7
    )
    recognizer = cv.FaceRecognizerSF.create(str(RECOGNIZER_MODEL_PATH), "")

    persons, known_embeddings = load_known_faces(detector, recognizer, FRIENDS_DIR)
    print("Loaded faces:", persons)

    camera = cv.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Couldn't open the camera")

    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                print("Couldn't read from the webcam")
                break

            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)

            if faces is not None:
                for face in faces:
                    curr_embedding = get_embedding(frame, face, recognizer)

                    best_index = -1
                    best_score = -1.0

                    for index, known_emb in enumerate(known_embeddings):
                        score = float(
                            recognizer.match(
                                curr_embedding,
                                known_emb,
                                cv.FaceRecognizerSF_FR_COSINE,
                            )
                        )
                        if score > best_score:
                            best_score = score
                            best_index = index

                    if best_index >= 0 and best_score >= RECOGNITION_THRESHOLD:
                        name = persons[best_index].upper()
                        display_score = best_score
                    else:
                        name = "UNKNOWN"
                        display_score = max(best_score, 0.0)

                    x, y, box_w, box_h = face[:4].astype(int)
                    cv.rectangle(
                        frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2
                    )
                    cv.putText(
                        frame,
                        f"{name} {display_score:.2f}",
                        (x, max(20, y - 10)),
                        cv.FONT_HERSHEY_COMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

            cv.imshow("Webcam", frame)
            if (cv.waitKey(1) & 0xFF) == ord("x"):
                break
    finally:
        camera.release()
        cv.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Exiting.")
        raise SystemExit(0)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)