from uniface.spoofing import MiniFASNet
import cv2 as cv
import numpy as np
import os
from pathlib import Path

# Path Settings
detector_path = r"C:\Users\USER\OpenCV\models\face_detection_yunet_2023mar.onnx"
recognizer_path = r"C:\Users\USER\OpenCV\models\face_recognition_sface_2021dec.onnx"
npz_path = Path(__file__).resolve().parent / "embeddings.npz"
#train_img_path = r"C:\Users\USER\OpenCV\Smart_Attendence_system\friends"

# Models Initialization
detector = cv.FaceDetectorYN.create(detector_path, "", (360, 360), score_threshold=0.8)
recognizer = cv.FaceRecognizerSF.create(recognizer_path, "")
spoofer = MiniFASNet()

# Constants
SPOOF_CONFIDENCE = 0.75
RECOGNITION_THRESHOLD = 0.363

class_names = []
known_embeddings = []

def get_embeddings(frame, face):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return embedding.flatten()

def iter_embeddings(new_embedding, embeddings_list):                      # Each embeddings_list contains 10 embeddings for each student
    score_list = []
    for embedding in embeddings_list:
        score = recognizer.match(new_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)
        score_list.append(score)
        return np.argmax(score_list)


# Load and encode all training images
"""for filename in os.listdir(train_img_path):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(train_img_path, filename)
    img = cv.imread(img_path)
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, face = detector.detect(img)

    if face is None or len(face) == 0:
        print(f"No face found in {filename}")
        continue

    embedding = get_embeddings(img, face[0])
    known_embeddings.append(embedding)
    class_names.append(os.path.splitext(filename)[0])

print(f"Enrolled students : {class_names}")"""

# Getting the embeddings and student names of the enrolled students
with np.load(npz_path) as data:
    enrolled_embeddings = data["embeddings"]
    student_ids = data["student_ids"]
    image_names = data["image_names"]

cap = cv.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Couldn't open the camera")

while True:
    success, frame = cap.read()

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

                for i, embeddings_list in enumerate(enrolled_embeddings):
                    score = iter_embeddings(new_embedding, embeddings_list)
                    if score > best_score:
                        best_score = score
                        best_index = i
                    
                if best_score > RECOGNITION_THRESHOLD and best_index>=0:
                    name = class_names[best_index]
                    #print(name)
                else:
                    name = "Unknown"

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(frame, name, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)


    cv.imshow("Frame", frame)
    if cv.waitKey(1) & 0xFF == ord('x'):
        break


cap.release()
cv.destroyAllWindows()
