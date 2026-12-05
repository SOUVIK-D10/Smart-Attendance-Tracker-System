import os
import numpy as np
import cv2 as cv

img_path = r"C:\Users\USER\OpenCV\Smart_Attendence_system\friends"
detector_path = r"C:\Users\USER\OpenCV\models\face_detection_yunet_2023mar.onnx"
recognizer_path = r"C:\Users\USER\OpenCV\models\face_recognition_sface_2021dec.onnx"

detector = cv.FaceDetectorYN.create(detector_path, "", (360,360), score_threshold=0.7)
recognizer = cv.FaceRecognizerSF.create(recognizer_path,"")

known_embeddings = []
persons = []

def get_embeddings(frame, face):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return embedding.flatten()

for file in os.listdir(img_path):
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
       continue

    image_path = os.path.join(img_path, file)
    image = cv.imread(image_path)

    if image is None:
        print(f"no image found in {file}")

    h,w = image.shape[:2]
    detector.setInputSize((w, h))
    _,face = detector.detect(image)

    if face is None or len(face) == 0:
        print("No face is detected ")
        continue

    known_embeddings.append(get_embeddings(image, face))
    persons.append(os.path.splitext(file)[0])


print("Loaded faces : ",persons)

if not known_embeddings:
    raise RuntimeError("No valid training face is found")

camera = cv.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Couldn't open the camera")

while True:
    success, frame = camera.read()

    if not success:
        print("Couldn't read from the webcam ")
        break

    h,w = frame.shape[:2]
    detector.setInputSize((w,h))
    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        print("No face is detected ")
        continue

    if faces is not None:
        for face in faces:
            curr_embedding = get_embeddings(frame, face)

            best_index=-1
            best_score=-1

            for index, embedding in enumerate(known_embeddings):
                score = recognizer.match(curr_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)

                if score > best_score:
                    best_score = score
                    best_index = index

            if best_index >=0 and best_score >=0.5:
                name = persons[best_index].upper()
            else: name ="UNKNOWN"
                
            x,y,w,h = face[:4].astype(int)
            cv.rectangle(frame, (x,y), (x+w,y+h), (0,255,0),2)
            cv.putText(frame, f"{name} {best_score:.2f}", (x,y-10), cv.FONT_HERSHEY_COMPLEX, 0.6, (0,255,0),2)

    cv.imshow("Webcam", frame)

    if cv.waitKey(1) & 0xFF == ord('x'):
        break


camera.release()
cv.destroyAllWindows()