"""Create SFace embeddings for each student's enrollment images.

Expected input layout (relative to this script)::

    students/
        student_001/  # exactly 10 images
        student_002/  # exactly 10 images

Each image must contain exactly one detectable face. The resulting NPZ file
contains 10  embedding and student ID for every successfully processed image.
"""

from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
STUDENTS_DIR = BASE_DIR / "students"
OUTPUT_PATH = BASE_DIR / "embeddings.npz"
MODELS_DIRS = (BASE_DIR.parent / "models", BASE_DIR)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGES_PER_STUDENT = 10
DETECTOR_FILENAME = "E:\\SLT Labs\\Group Projects\\Smart-Attendance-Tracker-System\\Footage-Analysis-Engine\\models\\yunet.onnx"
RECOGNIZER_FILENAME = "E:\\SLT Labs\\Group Projects\\Smart-Attendance-Tracker-System\\Footage-Analysis-Engine\\models\\sface.onnx"


def find_model(filename):
    for directory in MODELS_DIRS:
        model_path = directory / filename
        if model_path.is_file():
            return model_path
    expected_locations = ", ".join(str(directory / filename) for directory in MODELS_DIRS)
    raise FileNotFoundError(f"Model {filename!r} not found. Checked: {expected_locations}")


def create_embeddings():
    if not STUDENTS_DIR.is_dir():
        raise FileNotFoundError(
            f"Student image folder not found: {STUDENTS_DIR}. "
            "Create a folder for each student, with 10 images in each folder."
        )

    student_folders = sorted(path for path in STUDENTS_DIR.iterdir() if path.is_dir())
    if not student_folders:
        raise RuntimeError(f"No student folders found in {STUDENTS_DIR}")
    



    # Collecting all images for each student and validating the count
    images_by_student = {}
    for student_folder in student_folders:
        image_paths = sorted(
            path for path in student_folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(image_paths) != IMAGES_PER_STUDENT:
            raise ValueError(
                f"Student {student_folder.name!r} has {len(image_paths)} images; "
                f"expected exactly {IMAGES_PER_STUDENT}."
            )
        images_by_student[student_folder.name] = image_paths               # Images collected for each student




    detector = cv2.FaceDetectorYN.create(str(find_model(DETECTOR_FILENAME)), "", (320, 320), score_threshold=0.7)            # Detecter "YuNet"
    recognizer = cv2.FaceRecognizerSF.create(str(find_model(RECOGNIZER_FILENAME)), "")                                       # Recognizer "SFace"




    embeddings = []
    student_ids = []
    image_names = []

    for student_id, image_paths in images_by_student.items():
        current_student_embeddings = []

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            height, width = image.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
            if faces is None or len(faces) != 1:
                face_count = 0 if faces is None else len(faces)
                raise ValueError(f"Expected exactly one face in {image_path}; detected {face_count}.")

            aligned_face = recognizer.alignCrop(image, faces[0])
            embedding = recognizer.feature(aligned_face).flatten().astype(np.float32)
            current_student_embeddings.append(embedding)
            
        embeddings.append(current_student_embeddings)
        student_ids.append(student_id)
        image_names.append(image_path.name)


        print(f"Processed {len(image_paths)} images for {student_id}")

    np.savez_compressed(OUTPUT_PATH,embeddings=np.stack(embeddings),student_ids=np.asarray(student_ids),image_names=np.asarray(image_names),)
    print(f"Saved {len(embeddings)} embeddings for {len(student_ids)} students to {OUTPUT_PATH}")


if __name__ == "__main__":
    create_embeddings()
