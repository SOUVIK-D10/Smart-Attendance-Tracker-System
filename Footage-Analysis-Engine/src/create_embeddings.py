"""Create SFace embeddings for each student's enrollment images.

Expected input layout:

    data/students/
        student_001/  # one or more images
        student_002/  # one or more images

Each image must contain one detectable face. One or more images per student
are accepted. The resulting data/embeddings.npz file stores embeddings,
student IDs, and source filenames.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import (
    DETECTOR_MODEL_PATH,
    EMBEDDINGS_PATH,
    RECOGNIZER_MODEL_PATH,
    STUDENTS_DIR,
)

OUTPUT_PATH = EMBEDDINGS_PATH
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_embeddings(
    students_dir: Path = STUDENTS_DIR,
    output_path: Path = OUTPUT_PATH,
) -> Path:
    if not students_dir.is_dir():
        raise FileNotFoundError(
            f"Student image folder not found: {students_dir}. "
            "Create data/students/<student_id>/ and add one or more face images."
        )

    student_folders = sorted(
        path for path in students_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not student_folders:
        raise RuntimeError(f"No student folders found in {students_dir}")

    images_by_student: dict[str, list[Path]] = {}
    for student_folder in student_folders:
        image_paths = sorted(
            path for path in student_folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(
                f"Student {student_folder.name!r} has no supported images "
                f"({', '.join(sorted(IMAGE_EXTENSIONS))})."
            )
        images_by_student[student_folder.name] = image_paths

    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_MODEL_PATH), "", (320, 320), score_threshold=0.7
    )
    recognizer = cv2.FaceRecognizerSF.create(
        str(RECOGNIZER_MODEL_PATH), ""
    )

    embeddings: list[np.ndarray] = []
    student_ids: list[str] = []
    image_names: list[str] = []

    for student_id, image_paths in images_by_student.items():
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            height, width = image.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
            face_count = 0 if faces is None else len(faces)
            if faces is None or face_count != 1:
                raise ValueError(
                    f"Expected exactly one face in {image_path}; detected {face_count}."
                )

            aligned_face = recognizer.alignCrop(image, faces[0])
            embedding = recognizer.feature(aligned_face).flatten().astype(np.float32)

            embeddings.append(embedding)
            student_ids.append(student_id)
            image_names.append(image_path.relative_to(students_dir).as_posix())

        print(f"Processed {len(image_paths)} images for {student_id}")

    if not embeddings:
        raise RuntimeError("No embeddings were generated.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=np.stack(embeddings),
        student_ids=np.asarray(student_ids),
        image_names=np.asarray(image_names),
    )
    print(
        f"Saved {len(embeddings)} embeddings across "
        f"{len(set(student_ids))} students to {output_path}"
    )
    return output_path


if __name__ == "__main__":
    create_embeddings()