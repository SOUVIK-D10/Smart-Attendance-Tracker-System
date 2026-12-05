"""
Deployable face attendance application.

Run:
    python attendance_deploy.py

Enroll a person from the webcam:
    python attendance_deploy.py --enroll "Student Name"

The application records each enrolled person once per local day in
attendance.csv. Press X to exit.
"""

from __future__ import annotations

import argparse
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
    STUDENTS_DIR,
)
from create_embeddings import create_embeddings
from embedding_store import load_embeddings, match_embedding
from minifasnet_v2 import MiniFASNetV2


Box4 = tuple[float, float, float, float]


def refresh_embeddings() -> None:
    create_embeddings()


class MiniFASNetSpoofDetector:
    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MiniFASNetV2()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported MiniFASNet checkpoint: {model_path}")

        state_dict = {
            key.removeprefix("module."): value
            for key, value in checkpoint.items()
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, frame: np.ndarray, face, scale: float = 2.7) -> float:
        x, y, width, height = (float(value) for value in face[:4])
        if width <= 0 or height <= 0:
            return 0.0

        frame_height, frame_width = frame.shape[:2]
        effective_scale = min(
            (frame_height - 1) / height,
            (frame_width - 1) / width,
            scale,
        )
        if effective_scale <= 0:
            return 0.0

        center_x = x + width / 2.0
        center_y = y + height / 2.0
        half_w = (width * effective_scale) / 2.0
        half_h = (height * effective_scale) / 2.0

        left = int(round(center_x - half_w))
        top = int(round(center_y - half_h))
        right = int(round(center_x + half_w))
        bottom = int(round(center_y + half_h))

        if left < 0:
            right = min(frame_width - 1, right - left)
            left = 0
        if top < 0:
            bottom = min(frame_height - 1, bottom - top)
            top = 0
        if right > frame_width - 1:
            left = max(0, left - (right - (frame_width - 1)))
            right = frame_width - 1
        if bottom > frame_height - 1:
            top = max(0, top - (bottom - (frame_height - 1)))
            bottom = frame_height - 1

        if right <= left or bottom <= top:
            return 0.0

        patch = frame[top : bottom + 1, left : right + 1]
        patch = cv2.resize(patch, (80, 80), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.ascontiguousarray(patch))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device, dtype=torch.float32)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]

        return float(probabilities[1].item())


class FaceTrack:
    def __init__(self, track_id: int, box: Box4):
        self.track_id = track_id
        self.box = box
        self.live_frames = 0
        self.missed_frames = 0
        self.matched_name: str | None = None
        self.matched_similarity: float | None = None

    def update_liveness(self, live: bool, required_frames: int) -> bool:
        if live:
            self.live_frames += 1
        else:
            self.live_frames = 0
            self.matched_name = None
            self.matched_similarity = None
        return self.live_frames >= required_frames


class FaceTrackManager:
    def __init__(self, max_missed_frames: int = 8):
        self.max_missed_frames = max_missed_frames
        self.tracks: dict[int, FaceTrack] = {}
        self.next_track_id = 1

    @staticmethod
    def association_score(first: Box4, second: Box4) -> float | None:
        ax, ay, aw, ah = first
        bx, by, bw, bh = second

        intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        intersection = intersection_width * intersection_height
        union = aw * ah + bw * bh - intersection
        overlap = intersection / union if union > 0.0 else 0.0

        first_center = (ax + aw / 2.0, ay + ah / 2.0)
        second_center = (bx + bw / 2.0, by + bh / 2.0)
        distance = float(
            np.hypot(
                first_center[0] - second_center[0],
                first_center[1] - second_center[1],
            )
        )
        distance_limit = max(aw, ah, bw, bh) * 0.75

        if overlap < 0.1 and distance > distance_limit:
            return None

        distance_score = 0.25 * max(0.0, 1.0 - distance / max(distance_limit, 1.0))
        return overlap + distance_score

    def update(self, faces) -> list[FaceTrack]:
        boxes: list[Box4] = [
            (float(face[0]), float(face[1]), float(face[2]), float(face[3]))
            for face in faces
        ]
        candidates: list[tuple[float, int, int]] = []

        for face_index, box in enumerate(boxes):
            for track_id, track in self.tracks.items():
                score = self.association_score(box, track.box)
                if score is not None:
                    candidates.append((score, face_index, track_id))

        candidates.sort(key=lambda item: item[0], reverse=True)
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
                self.tracks[track_id] = FaceTrack(track_id, box)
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


def create_detector(detector_path: Path):
    return cv2.FaceDetectorYN.create(
        str(detector_path), "", (320, 320), score_threshold=0.7
    )


def create_recognizer(recognizer_path: Path):
    return cv2.FaceRecognizerSF.create(str(recognizer_path), "")


def get_embedding(frame: np.ndarray, face, recognizer) -> np.ndarray:
    aligned = recognizer.alignCrop(frame, face)
    feature = recognizer.feature(aligned)
    return np.ascontiguousarray(np.asarray(feature, dtype=np.float32).reshape(1, -1))


def match_face(
    frame: np.ndarray,
    face,
    recognizer,
    names: list[str],
    known_embeddings: list[np.ndarray],
    threshold: float,
) -> tuple[str, float]:
    embedding = get_embedding(frame, face, recognizer)
    return match_embedding(
        embedding,
        names,
        known_embeddings,
        recognizer,
        threshold,
    )


def load_today_attendance(path: Path, date_text: str) -> set[str]:
    marked_names: set[str] = set()
    if not path.exists():
        return marked_names

    with path.open("r", newline="", encoding="utf-8-sig") as attendance_file:
        reader = csv.DictReader(attendance_file)
        required = {"date", "time", "name", "similarity"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "attendance.csv must have date,time,name,similarity columns"
            )
        for row in reader:
            row_date = (row.get("date") or "").strip()
            row_name = (row.get("name") or "").strip()
            if row_date == date_text and row_name:
                marked_names.add(row_name)

    return marked_names


def record_attendance(
    path: Path,
    name: str,
    similarity: float,
    marked_names: set[str],
    now: datetime,
) -> str:
    clean_name = name.strip()
    if not clean_name:
        return "Invalid name"

    date_text = now.strftime("%Y-%m-%d")
    if clean_name in marked_names:
        return "Already recorded today"

    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as attendance_file:
        writer = csv.writer(attendance_file)
        if not file_exists:
            writer.writerow(("date", "time", "name", "similarity"))
        writer.writerow((
            date_text,
            now.strftime("%H:%M:%S"),
            clean_name,
            f"{similarity:.4f}",
        ))
        attendance_file.flush()

    marked_names.add(clean_name)
    return "Attendance recorded"


def enroll_person(detector, recognizer, name: str, camera_index: int) -> bool:
    clean_name = "".join(
        character for character in name.strip() if character not in '\\/:*?"<>|'
    ).strip()
    if not clean_name or clean_name in {".", ".."}:
        raise ValueError("Enrollment name contains no usable characters")

    student_dir = STUDENTS_DIR / clean_name
    student_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    print("Position one clear face in the frame.")
    print("Press S to save the enrollment, or X to cancel.")

    saved = False
    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError("Could not read a frame from the camera")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            display_frame = frame.copy()
            if faces is not None:
                for face in faces:
                    x, y, box_width, box_height = face[:4].astype(int)
                    cv2.rectangle(
                        display_frame,
                        (x, y),
                        (x + box_width, y + box_height),
                        (0, 255, 0),
                        2,
                    )

            cv2.putText(
                display_frame,
                f"Enrolling: {clean_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Enroll Face", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if faces is None or len(faces) != 1:
                    print("Enrollment failed: keep exactly one clear face visible")
                    continue

                try:
                    _ = get_embedding(frame, faces[0], recognizer)
                except cv2.error as exc:
                    print(f"Enrollment failed: could not align face ({exc})")
                    continue

                output_path = student_dir / (
                    f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                )
                if not cv2.imwrite(str(output_path), frame):
                    raise RuntimeError(f"Failed to write enrollment image to {output_path}")
                print(f"Saved enrollment: {output_path}")
                saved = True
                break
            if key == ord("x"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return saved


def run_attendance(args, detector, recognizer, antispoof_path: Path) -> None:
    anti_spoof = MiniFASNetSpoofDetector(antispoof_path)
    student_ids, known_embeddings = load_embeddings(EMBEDDINGS_PATH)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    attendance_date = datetime.now().strftime("%Y-%m-%d")
    marked_names = load_today_attendance(ATTENDANCE_PATH, attendance_date)
    face_tracks = FaceTrackManager()

    print("Attendance system ready. Press X in the camera window to exit.")
    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError("Could not read a frame from the camera")

            now = datetime.now()
            today = now.strftime("%Y-%m-%d")
            if today != attendance_date:
                attendance_date = today
                marked_names = load_today_attendance(ATTENDANCE_PATH, today)

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            detected_faces = [] if faces is None else list(faces)
            tracks = face_tracks.update(detected_faces)

            for face, track in zip(detected_faces, tracks):
                live_score = anti_spoof.predict(frame, face)
                is_live = live_score >= args.spoof_threshold
                verified = track.update_liveness(is_live, args.live_frames)

                x, y, box_width, box_height = face[:4].astype(int)
                color = (0, 255, 0) if verified else (0, 165, 255)
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    color,
                    2,
                )

                if not is_live:
                    label = f"ID {track.track_id}: SPOOF ({live_score:.2f})"
                elif not verified:
                    label = (
                        f"ID {track.track_id}: Checking live "
                        f"({track.live_frames}/{args.live_frames})"
                    )
                else:
                    if track.matched_name is None:
                        name, similarity = match_face(
                            frame,
                            face,
                            recognizer,
                            student_ids,
                            known_embeddings,
                            args.recognition_threshold,
                        )
                        track.matched_name = name
                        track.matched_similarity = similarity
                    else:
                        name = track.matched_name
                        similarity = track.matched_similarity or 0.0

                    if name == "UNKNOWN":
                        label = f"ID {track.track_id}: Unknown ({similarity:.2f})"
                    else:
                        result = record_attendance(
                            ATTENDANCE_PATH,
                            name,
                            similarity,
                            marked_names,
                            now,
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
                f"Detected faces: {len(detected_faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Deployable Face Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("x"):
                break
    except KeyboardInterrupt:
        print("Exiting attendance system.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Deployable face attendance system")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument(
        "--recognition-threshold",
        type=float,
        default=0.363,
        help="Minimum SFace cosine similarity",
    )
    parser.add_argument(
        "--spoof-threshold",
        type=float,
        default=0.90,
        help="Minimum MiniFASNet live probability",
    )
    parser.add_argument(
        "--live-frames",
        type=int,
        default=5,
        help="Consecutive live frames required before recognition",
    )
    parser.add_argument(
        "--enroll",
        metavar="NAME",
        help="Open the camera and save a single-face enrollment",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.live_frames < 1:
        raise ValueError("--live-frames must be at least 1")

    required_models = (
        DETECTOR_MODEL_PATH,
        RECOGNIZER_MODEL_PATH,
        ANTISPOOF_MODEL_PATH,
    )
    for model_path in required_models:
        if not model_path.is_file():
            raise FileNotFoundError(f"Required model not found: {model_path}")

    detector = create_detector(DETECTOR_MODEL_PATH)
    print(f"Using detector model: {DETECTOR_MODEL_PATH}")
    print(f"Using recognizer model: {RECOGNIZER_MODEL_PATH}")
    recognizer = create_recognizer(RECOGNIZER_MODEL_PATH)

    if args.enroll:
        if not enroll_person(detector, recognizer, args.enroll, args.camera):
            print("Enrollment cancelled")
            return 0
        refresh_embeddings()
        print("Enrollment complete; saved embeddings were refreshed")
        return 0

    run_attendance(args, detector, recognizer, ANTISPOOF_MODEL_PATH)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)