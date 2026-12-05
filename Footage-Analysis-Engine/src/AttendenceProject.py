from pathlib import Path

import cv2 as cv
import face_recognition
import numpy as np

from config import LEGACY_FACES_DIR

TRAIN_DIR = LEGACY_FACES_DIR
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def load_known_encodings(train_dir: Path) -> tuple[list[str], list[np.ndarray]]:
    encodings: list[np.ndarray] = []
    names: list[str] = []

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training folder not found: {train_dir}")

    for file_path in sorted(train_dir.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_EXTS:
            continue

        bgr = cv.imread(str(file_path))
        if bgr is None:
            print(f"Skipping unreadable image: {file_path.name}")
            continue

        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if not boxes:
            print(f"No face found in: {file_path.name}")
            continue

        face_encs = face_recognition.face_encodings(rgb, known_face_locations=[boxes[0]])
        if not face_encs:
            print(f"Could not encode face in: {file_path.name}")
            continue

        encodings.append(face_encs[0])
        names.append(file_path.stem.upper())

    return names, encodings


def main() -> None:
    class_names, encodelist_known = load_known_encodings(TRAIN_DIR)
    print("Loaded:", class_names)
    if not encodelist_known:
        raise RuntimeError("No valid training faces found.")

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                print("Failed to read frame from camera.")
                break

            # Downscale once for faster HOG detection & encoding
            small_bgr = cv.resize(frame, (0, 0), fx=0.5, fy=0.5)
            small_rgb = cv.cvtColor(small_bgr, cv.COLOR_BGR2RGB)

            face_locs = face_recognition.face_locations(small_rgb, model="hog")
            face_encs = face_recognition.face_encodings(small_rgb, known_face_locations=face_locs)

            for encode_face, (top, right, bottom, left) in zip(face_encs, face_locs):
                name = "UNKNOWN"
                if encodelist_known:
                    distances = face_recognition.face_distance(encodelist_known, encode_face)
                    best_idx = int(np.argmin(distances))
                    matches = face_recognition.compare_faces(encodelist_known, encode_face)
                    if matches[best_idx]:
                        name = class_names[best_idx]

                # Scale coordinates back to original frame resolution
                x1, y1, x2, y2 = left * 2, top * 2, right * 2, bottom * 2
                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(
                    frame,
                    name,
                    (x1, max(20, y1 - 10)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            cv.imshow("Webcam", frame)
            if (cv.waitKey(1) & 0xFF) == ord("x"):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()