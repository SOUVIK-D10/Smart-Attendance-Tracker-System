"""Standalone face attendance using MiniFASNetV2 anti-spoof inference.

Create ``data/embeddings.npz`` by running ``python src/create_embeddings.py``
from the engine root, then run ``python src/attendance_system.py``. The deploy
runner can enroll people with ``python src/attendance_deploy.py --enroll NAME``.
Both runners store attendance once per student per local day in
``data/attendance.csv``. MiniFASNet is a research model; validate its threshold
and performance with the cameras and attack types used in your environment.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from config import (
    ANTISPOOF_MODEL_PATH,
    ATTENDANCE_PATH,
    DETECTOR_MODEL_PATH,
    EMBEDDINGS_PATH,
    RECOGNIZER_MODEL_PATH,
)
from embedding_store import load_embeddings, match_embedding
from minifasnet_v2 import MiniFASNetV2


CAMERA_INDEX = 0
RECOGNITION_THRESHOLD = 0.363
ANTISPOOF_LIVE_CLASS = 1
ANTISPOOF_LIVE_THRESHOLD = 0.90
ANTISPOOF_REQUIRED_FRAMES = 5
ANTISPOOF_FACE_SCALE = 2.7


class MiniFASNetAntiSpoof:
    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MiniFASNetV2()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported MiniFASNet checkpoint: {model_path}")

        state_dict = {
            key.removeprefix("module."): value for key, value in checkpoint.items()
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, frame: np.ndarray, face) -> tuple[int, float]:
        x, y, width, height = (float(value) for value in face[:4])
        if width <= 0 or height <= 0:
            return 0, 0.0

        frame_height, frame_width = frame.shape[:2]
        max_x = frame_width - 1
        max_y = frame_height - 1
        if max_x <= 0 or max_y <= 0:
            return 0, 0.0

        scale = min(max_y / height, max_x / width, ANTISPOOF_FACE_SCALE)
        if scale <= 0:
            return 0, 0.0

        center_x = x + width / 2.0
        center_y = y + height / 2.0
        half_w = (width * scale) / 2.0
        half_h = (height * scale) / 2.0

        left = int(round(center_x - half_w))
        top = int(round(center_y - half_h))
        right = int(round(center_x + half_w))
        bottom = int(round(center_y + half_h))

        if left < 0:
            right = min(max_x, right - left)
            left = 0
        if top < 0:
            bottom = min(max_y, bottom - top)
            top = 0
        if right > max_x:
            left = max(0, left - (right - max_x))
            right = max_x
        if bottom > max_y:
            top = max(0, top - (bottom - max_y))
            bottom = max_y

        left = max(0, left)
        top = max(0, top)
        if right <= left or bottom <= top:
            return 0, 0.0

        # The checkpoint's ToTensor transform keeps image values in [0, 255].
        face_patch = frame[top : bottom + 1, left : right + 1]
        patch = cv2.resize(face_patch, (80, 80), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.ascontiguousarray(patch))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        label = int(torch.argmax(probabilities).item())
        return label, float(probabilities[ANTISPOOF_LIVE_CLASS].item())


class FaceTrack:
    def __init__(self, box, track_id: int):
        self.track_id = track_id
        self.box = box
        self.consecutive_live_frames = 0
        self.missed_frames = 0
        self.matched_name: str | None = None
        self.matched_similarity: float | None = None

    def update_liveness(self, is_live: bool) -> bool:
        if is_live:
            self.consecutive_live_frames += 1
        else:
            self.consecutive_live_frames = 0
            self.matched_name = None
            self.matched_similarity = None
        return self.consecutive_live_frames >= ANTISPOOF_REQUIRED_FRAMES


class FaceTrackManager:
    """Associate detections across frames and maintain independent live streaks."""

    def __init__(self, max_missed_frames: int = 8):
        self.max_missed_frames = max_missed_frames
        self.tracks: dict[int, FaceTrack] = {}
        self.next_track_id = 1

    @staticmethod
    def _association_score(first, second):
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        intersection = intersection_width * intersection_height
        union = aw * ah + bw * bh - intersection
        overlap = intersection / union if union > 0 else 0.0

        first_center = (ax + aw / 2.0, ay + ah / 2.0)
        second_center = (bx + bw / 2.0, by + bh / 2.0)
        distance = np.hypot(
            first_center[0] - second_center[0],
            first_center[1] - second_center[1],
        )
        distance_limit = max(aw, ah, bw, bh) * 0.75
        if overlap < 0.1 and distance > distance_limit:
            return None
        return overlap + 0.25 * max(0.0, 1.0 - distance / max(distance_limit, 1.0))

    def update(self, faces) -> list[FaceTrack]:
        boxes = [tuple(float(value) for value in face[:4]) for face in faces]
        candidates = []
        for face_index, box in enumerate(boxes):
            for track_id, track in self.tracks.items():
                score = self._association_score(box, track.box)
                if score is not None:
                    candidates.append((score, face_index, track_id))

        candidates.sort(reverse=True)
        assignments: dict[int, int] = {}
        used_tracks: set[int] = set()
        for _, face_index, track_id in candidates:
            if face_index not in assignments and track_id not in used_tracks:
                assignments[face_index] = track_id
                used_tracks.add(track_id)

        for track in self.tracks.values():
            if track.track_id not in used_tracks:
                track.missed_frames += 1

        for face_index, box in enumerate(boxes):
            if face_index not in assignments:
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = FaceTrack(box, track_id)
                assignments[face_index] = track_id
            else:
                track_id = assignments[face_index]
                self.tracks[track_id].box = box
                self.tracks[track_id].missed_frames = 0

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.missed_frames > self.max_missed_frames
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return [self.tracks[assignments[index]] for index in range(len(boxes))]


def require_models(
    detector_path: Path, recognizer_path: Path, antispoof_path: Path
) -> None:
    for model_path in (detector_path, recognizer_path, antispoof_path):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required face model not found: {model_path}")


def load_today_attendance(path: Path, today: str) -> set[str]:
    marked_names: set[str] = set()
    if not path.exists():
        return marked_names

    with path.open("r", newline="", encoding="utf-8-sig") as attendance_file:
        reader = csv.DictReader(attendance_file)
        required_columns = {"date", "time", "name", "similarity"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"Attendance file must contain columns: {', '.join(sorted(required_columns))}"
            )
        for row in reader:
            row_date = (row.get("date") or "").strip()
            row_name = (row.get("name") or "").strip()
            if row_date == today and row_name:
                marked_names.add(row_name)

    return marked_names


def record_attendance(
    path: Path,
    name: str,
    similarity: float,
    marked_names: set[str],
    now: datetime | None = None,
) -> str:
    clean_name = name.strip()
    if not clean_name:
        return "Invalid name"

    now = datetime.now() if now is None else now
    date_text = now.strftime("%Y-%m-%d")
    if clean_name in marked_names:
        return "Already recorded today"

    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as attendance_file:
        writer = csv.writer(attendance_file)
        if not file_exists:
            writer.writerow(("date", "time", "name", "similarity"))
        writer.writerow((date_text, now.strftime("%H:%M:%S"), clean_name, f"{similarity:.4f}"))
        attendance_file.flush()

    marked_names.add(clean_name)
    return "Attendance recorded"


def match_face(
    frame: np.ndarray,
    face,
    recognizer,
    student_ids: list[str],
    known_embeddings: list[np.ndarray],
) -> tuple[str, float]:
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return match_embedding(
        embedding,
        student_ids,
        known_embeddings,
        recognizer,
        RECOGNITION_THRESHOLD,
    )


def run_attendance_system() -> int:
    require_models(
        DETECTOR_MODEL_PATH,
        RECOGNIZER_MODEL_PATH,
        ANTISPOOF_MODEL_PATH,
    )

    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_MODEL_PATH), "", (320, 320), score_threshold=0.7
    )
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL_PATH), "")
    anti_spoof = MiniFASNetAntiSpoof(ANTISPOOF_MODEL_PATH)
    student_ids, known_embeddings = load_embeddings(EMBEDDINGS_PATH)
    attendance_date = datetime.now().strftime("%Y-%m-%d")
    marked_names = load_today_attendance(ATTENDANCE_PATH, attendance_date)
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}")

    face_tracks = FaceTrackManager()
    print("Attendance system ready. Press X in the camera window to exit.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera")

            now = datetime.now()
            today = now.strftime("%Y-%m-%d")
            if today != attendance_date:
                marked_names = load_today_attendance(ATTENDANCE_PATH, today)
                attendance_date = today

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            detected_faces = [] if faces is None else list(faces)
            tracks = face_tracks.update(detected_faces)
            status = f"Detected faces: {len(detected_faces)}"

            for face, track in zip(detected_faces, tracks):
                label_index, live_score = anti_spoof.predict(frame, face)
                is_live = (
                    label_index == ANTISPOOF_LIVE_CLASS
                    and live_score >= ANTISPOOF_LIVE_THRESHOLD
                )
                verified = track.update_liveness(is_live)
                x, y, face_width, face_height = face[:4].astype(int)
                color = (0, 255, 0) if verified else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x + face_width, y + face_height), color, 2)

                if not is_live:
                    label = f"ID {track.track_id}: SPOOF ({live_score:.2f})"
                elif not verified:
                    label = (
                        f"ID {track.track_id}: Checking live "
                        f"({track.consecutive_live_frames}/{ANTISPOOF_REQUIRED_FRAMES})"
                    )
                else:
                    if track.matched_name is None:
                        name, similarity = match_face(
                            frame, face, recognizer, student_ids, known_embeddings
                        )
                        if name != "UNKNOWN":
                            track.matched_name = name
                            track.matched_similarity = similarity
                    else:
                        name = track.matched_name
                        similarity = track.matched_similarity or 0.0

                    if name == "UNKNOWN":
                        label = f"ID {track.track_id}: Unknown ({similarity:.2f})"
                    else:
                        result = record_attendance(
                            ATTENDANCE_PATH, name, similarity, marked_names, now
                        )
                        label = f"{name}: {result} ({similarity:.2f})"

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Face Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("x"):
                break
    except KeyboardInterrupt:
        print("Exiting attendance system.")
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run_attendance_system())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)