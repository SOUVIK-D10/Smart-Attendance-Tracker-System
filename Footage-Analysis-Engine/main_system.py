import cv2 as cv
import numpy as np
import pandas as pd
from datetime import datetime

from pathlib import Path

from uniface.spoofing import MiniFASNet

# Path Settings
DETECTOR_FILENAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILENAME = "face_recognition_sface_2021dec.onnx"
ANTISPOOF_FILENAME = "2.7_80x80_MiniFASNetV2.pth"

base_dir = Path(__file__).resolve().parent
detector_path = base_dir.parent / "models" / DETECTOR_FILENAME
recognizer_path = base_dir.parent / "models" / RECOGNIZER_FILENAME
npz_path = base_dir / "embeddings.npz"
#train_img_path = r"C:\Users\USER\OpenCV\Smart_Attendence_system\friends"

# Models Initialization
detector = cv.FaceDetectorYN.create(detector_path, "", (360, 360), score_threshold=0.8)
recognizer = cv.FaceRecognizerSF.create(recognizer_path, "")
spoofer = MiniFASNet()

# Constants
SPOOF_CONFIDENCE = 0.75
RECOGNITION_THRESHOLD = 0.363


def get_embeddings(frame, face):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return embedding.flatten()


def iter_embeddings(new_embedding, embeddings_list):                      # Each embeddings_list contains 10 embeddings for each student
    score_list = []
    for embedding in embeddings_list:
        score = recognizer.match(new_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)
        score_list.append(score)
    return np.max(score_list)


def update_entry(student_id, time_in):
    if student_id in record.index:
        record.at[student_id, "time_in"].append(time_in)
    else: raise ValueError(f"Student ID {student_id} not found in the record.")

def update_exit(student_id, time_out):
    if student_id in record.index:
        record.at[student_id, "time_out"].append(time_out)
    else: raise ValueError(f"Student ID {student_id} not found in the record.")


# Getting the embeddings, student Ids and Student names from the embeddings.npz file

with np.load(npz_path) as data:
    enrolled_embeddings = data["embeddings"]
    student_ids = data["student_ids"]
    image_names = data["image_names"]


# Dataframe to track time in and time out for each student

record = pd.DataFrame(
    {
        "time_in": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object),
        "time_out": pd.Series([[] for _ in student_ids], index=student_ids, dtype=object),
    }
)
record["insideClass"] = False




# Start recording video from the camera

camera_in = cv.VideoCapture(0)

if not camera_in.isOpened():
    raise RuntimeError("Couldn't open the camera")

while True:
    success, frame = camera_in.read()

    if not success:
        raise RuntimeError("Failed to read frame from camera.")

    h,w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            x, y, box_w, box_h = face[:4].astype(int)

            # YuNet uses [x, y, width, height]; MiniFASNet needs [x1, y1, x2, y2].
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + box_w)
            y2 = min(h, y + box_h)

            if x2 <= x1 or y2 <= y1:
                continue

            result = spoofer.predict(frame, (x1, y1, x2, y2))

            # If the face is real and the confidence is above the threshold, proceed with recognition
            if result.is_real and result.confidence > SPOOF_CONFIDENCE:                                
                new_embedding = get_embeddings(frame, face)

                best_index = -1
                best_score= -1

                for i, embedding_list in enumerate(enrolled_embeddings):
                    score = iter_embeddings(new_embedding, embedding_list)
                    if score > best_score:
                        best_score = score
                        best_index = i
                    
                if best_score > RECOGNITION_THRESHOLD and best_index>=0:
                    s_id = student_ids[best_index]
                    name = image_names[best_index]
                    time_in = datetime.now().strftime("%H-%M-%S")
                    update_entry(s_id,datetime.strptime(time_in, "%H-%M-%S"))
                else:
                    s_id = "Unknown"
                    name = "Unknown"
                    time_in = None
                    best_score = 0.0

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(frame, f"{name}:{s_id} {time_in}{best_score:.2f}", (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    
    cv.imshow("Frame", frame)
    if cv.waitKey(1) & 0xFF == ord('x'):
        break



camera_in.release()
cv.destroyAllWindows()

print(record)
