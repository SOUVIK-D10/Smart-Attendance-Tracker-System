import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from uniface.spoofing import MiniFASNet

# Set FFmpeg RTSP transport/timeout options before opening streams.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000",
)

# Path Settings
DETECTOR_FILENAME = "yunet.onnx"
RECOGNIZER_FILENAME = "sface.onnx"
ANTISPOOF_FILENAME = "2.7_80x80_MiniFASNetV2.pth"

base_dir = Path(__file__).resolve().parent
detector_path = base_dir.parent / "models" / DETECTOR_FILENAME
recognizer_path = base_dir.parent / "models" / RECOGNIZER_FILENAME
npz_path = base_dir / "embeddings.npz"
# train_img_path = r"C:\Users\USER\OpenCV\Smart_Attendence_system\friends"

# Constants
SPOOF_CONFIDENCE = 0.75
RECOGNITION_THRESHOLD = 0.363


def create_models():
    detector = cv.FaceDetectorYN.create(
        str(detector_path), "", (360, 360), score_threshold=0.8
    )
    recognizer = cv.FaceRecognizerSF.create(str(recognizer_path), "")
    spoofer = MiniFASNet()
    return detector, recognizer, spoofer


def get_embeddings(frame, face, recognizer):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return embedding.flatten()


def iter_embeddings(new_embedding, embeddings_list, recognizer):
    arr = np.asarray(embeddings_list, dtype=np.float32)
    if arr.ndim == 1:
        candidates = [arr]
    else:
        candidates = arr

    score_list = []
    for embedding in candidates:
        score = recognizer.match(
            new_embedding,
            np.asarray(embedding, dtype=np.float32),
            cv.FaceRecognizerSF_FR_COSINE,
        )
        score_list.append(score)
    return float(np.max(score_list)) if score_list else -1.0


def update_record(record, student_id, column, timestamp):
    if student_id not in record.index:
        raise ValueError(f"Student ID {student_id} not found in the attendance record.")
    record.at[student_id, column].append(timestamp)


def process_frame(frame, record, timestamp_column, detector, recognizer, spoofer):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    if faces is None:
        return frame

    for face in faces:
        x, y, box_width, box_height = face[:4].astype(int)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + box_width)
        y2 = min(height, y + box_height)

        if x2 <= x1 or y2 <= y1:
            continue

        result = spoofer.predict(frame, (x1, y1, x2, y2))
        if not (result.is_real and result.confidence > SPOOF_CONFIDENCE):
            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv.putText(
                frame,
                f"SPOOF {result.confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
            continue

        new_embedding = get_embeddings(frame, face, recognizer)
        best_index = -1
        best_score = -1.0

        for index, embedding_list in enumerate(enrolled_embeddings):
            score = iter_embeddings(new_embedding, embedding_list, recognizer)
            if score > best_score:
                best_score = score
                best_index = index

        if best_index >= 0 and best_score > RECOGNITION_THRESHOLD:
            student_id = student_ids[best_index]
            name = image_names[best_index]
            timestamp = datetime.now()
            update_record(record, student_id, timestamp_column, timestamp)
            display_timestamp = timestamp.strftime("%H:%M:%S")
        else:
            student_id = "Unknown"
            name = "Unknown"
            display_timestamp = ""
            best_score = 0.0

        cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv.putText(
            frame,
            f"{name}:{student_id} {display_timestamp} {best_score:.2f}",
            (x1, max(20, y1 - 10)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

    return frame


# Load embeddings, student IDs, and names from embeddings.npz.
with np.load(npz_path) as data:
    enrolled_embeddings = data["embeddings"]
    student_ids = data["student_ids"]
    image_names = data["image_names"]

# DataFrames to track time_in and time_out per student.
record_in = pd.DataFrame(
    {
        "time_in": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object),
    }
)
record_out = pd.DataFrame(
    {
        "time_out": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object),
    }
)


def read_and_process(camera, camera_name, record, timestamp_column, models):
    success, frame = camera.read()
    if not success or frame is None:
        raise RuntimeError(f"Failed to read a frame from the {camera_name} camera.")

    detector, recognizer, spoofer = models
    return process_frame(frame, record, timestamp_column, detector, recognizer, spoofer)


# Configure both RTSP streams via environment variables.
url_in = os.environ.get("CAMERA_IN_URL", "rtsp://10.127.161.113:8554/video").strip()
url_out = os.environ.get("CAMERA_OUT_URL", "rtsp://192.0.0.4:8554/video").strip()
if not url_in:
    raise ValueError("Set CAMERA_IN_URL to the incoming camera's RTSP URL.")
if not url_out:
    raise ValueError("Set CAMERA_OUT_URL to the outgoing camera's RTSP URL.")

models_in = create_models()
models_out = create_models()
camera_in = cv.VideoCapture(url_in, cv.CAP_FFMPEG)
camera_out = cv.VideoCapture(url_out, cv.CAP_FFMPEG)

try:
    if not camera_in.isOpened():
        raise RuntimeError(f"Couldn't open the incoming camera: {url_in}")
    if not camera_out.isOpened():
        raise RuntimeError(f"Couldn't open the outgoing camera: {url_out}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        while True:
            incoming = executor.submit(
                read_and_process,
                camera_in,
                "incoming",
                record_in,
                "time_in",
                models_in,
            )
            outgoing = executor.submit(
                read_and_process,
                camera_out,
                "outgoing",
                record_out,
                "time_out",
                models_out,
            )

            frame_in = incoming.result()
            frame_out = outgoing.result()

            # cv.imshow("Incoming Camera", frame_in)
            # cv.imshow("Outgoing Camera", frame_out)
            if cv.waitKey(1) & 0xFF == ord("x"):
                break
finally:
    camera_in.release()
    camera_out.release()
    try:
        cv.destroyAllWindows()
    except cv.error:
        pass
    print("Incoming records:")
    print(record_in)
    print("Outgoing records:")
    print(record_out)