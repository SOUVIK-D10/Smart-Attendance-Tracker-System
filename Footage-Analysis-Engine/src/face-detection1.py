from __future__ import annotations

import sys
from pathlib import Path

import cv2 as cv
import face_recognition
import numpy as np

from config import DEMO_TRAIN_IMAGE_PATH, DEMO_VALIDATION_IMAGE_PATH

def extract_first_face(image_path: Path):
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # load_image_file returns an RGB numpy array
    rgb = face_recognition.load_image_file(str(image_path))
    if rgb is None or rgb.size == 0:
        raise ValueError(f"Empty or unreadable image data: {image_path}")

    boxes = face_recognition.face_locations(rgb)
    if not boxes:
        raise ValueError(f"No face detected in: {image_path}")

    encodings = face_recognition.face_encodings(rgb, known_face_locations=[boxes[0]])
    if not encodings:
        raise ValueError(f"Could not compute encoding for: {image_path}")

    encoding = np.asarray(encodings[0], dtype=np.float64)
    if encoding.size == 0 or not np.isfinite(encoding).all():
        raise ValueError(f"Invalid encoding values in: {image_path}")

    return rgb, boxes[0], encoding


def draw_box_and_show(
    win_name: str,
    rgb_img: np.ndarray,
    box: tuple[int, int, int, int],
    label: str | None = None,
) -> None:
    top, right, bottom, left = box
    # Convert RGB -> BGR for OpenCV display/drawing
    bgr = cv.cvtColor(rgb_img, cv.COLOR_RGB2BGR)
    cv.rectangle(bgr, (left, top), (right, bottom), (255, 255, 0), 2)
    if label:
        cv.putText(
            bgr,
            label,
            (left, max(25, top - 10)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
    cv.imshow(win_name, bgr)


def main() -> int:
    rgb1, box1, enc1 = extract_first_face(DEMO_TRAIN_IMAGE_PATH)
    rgb2, box2, enc2 = extract_first_face(DEMO_VALIDATION_IMAGE_PATH)

    matched = bool(face_recognition.compare_faces([enc1], enc2)[0])
    distance = float(face_recognition.face_distance([enc1], enc2)[0])
    print(f"Match: {matched}, Distance: {distance:.4f}")

    try:
        draw_box_and_show("Reference Face", rgb1, box1)
        draw_box_and_show(
            "Test Face", rgb2, box2, label=f"Match={matched} d={distance:.2f}"
        )
        cv.waitKey(0)
    finally:
        cv.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        cv.destroyAllWindows()
        print("Interrupted.")
        raise SystemExit(0)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        cv.destroyAllWindows()
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)