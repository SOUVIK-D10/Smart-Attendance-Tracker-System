import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from deepface import DeepFace
from app.capture.camera import CameraCapture
from app.config import settings


POSE_STEPS: list[tuple[str, str]] = [
    ("CENTER", "Look straight into the center box"),
    ("LEFT", "Turn face slightly LEFT (toward <- arrow)"),
    ("RIGHT", "Turn face slightly RIGHT (toward -> arrow)"),
    ("TILT", "Tilt chin slightly UP or DOWN"),
    ("NEUTRAL", "Relax face & keep natural expression"),
]


class _EnrollPreviewState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None

    def set_frame(self, img: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with self._lock:
                self._jpeg = encoded.tobytes()

    def get_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg


def _start_enroll_preview_server(
    state: _EnrollPreviewState,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    class EnrollPreviewHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = (
                    "<html><head><title>Enrollment Live Guide</title>"
                    "<style>body{background:#0f172a;color:#f8fafc;font-family:sans-serif;text-align:center;}"
                    "img{max-width:90vw;border:2px solid #38bdf8;border-radius:8px;margin-top:12px;}</style></head>"
                    "<body><h3>Enrollment Live Guide</h3><img src='/stream' /></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = state.get_jpeg()
                        if jpg is not None:
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                            )
                        threading.Event().wait(0.05)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), EnrollPreviewHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _extract_first_record(source: str | np.ndarray) -> tuple[np.ndarray, dict[str, Any]] | None:
    reps = DeepFace.represent(
        img_path=source,
        model_name=settings.MODEL_NAME,
        detector_backend=settings.DETECTOR_BACKEND,
        enforce_detection=True,
        anti_spoofing=False,
    )
    if not isinstance(reps, list) or not reps:
        return None
    records: list[Any] = reps[0] if isinstance(reps[0], list) else reps
    for rec in records:
        if isinstance(rec, dict) and "embedding" in rec:
            emb = np.array(rec["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            norm_emb = emb / norm if norm > 0 else emb
            area = rec.get("facial_area")
            return norm_emb, area if isinstance(area, dict) else {}
    return None


def _save_face_crop(
    frame: np.ndarray,
    area: dict[str, Any],
    out_path: Path,
    pad_ratio: float = 0.25,
) -> None:
    try:
        x = int(area["x"])
        y = int(area["y"])
        w = int(area["w"])
        h = int(area["h"])
    except (KeyError, TypeError, ValueError):
        return

    if w <= 0 or h <= 0:
        return

    h_img, w_img = frame.shape[:2]
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    if x2 > x1 and y2 > y1:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), frame[y1:y2, x1:x2])


def _render_visual_guide(
    frame: np.ndarray,
    pose_code: str,
    instruction: str,
    sample_num: int,
    total_samples: int,
    detected_area: dict[str, Any] | None = None,
    captured: bool = False,
) -> np.ndarray:
    """Draws a target region, directional side cue, and detected face box onto a copy of frame."""
    canvas = frame.copy()
    h_img, w_img = canvas.shape[:2]

    # 1. Recommended face target box in the center-upper region
    box_w = int(w_img * 0.34)
    box_h = int(h_img * 0.48)
    tx1 = (w_img - box_w) // 2
    ty1 = max(24, (h_img - box_h) // 2 - 10)
    tx2 = tx1 + box_w
    ty2 = ty1 + box_h
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (255, 200, 0), 2)

    # 2. Directional side indicator on screen
    mid_y = (ty1 + ty2) // 2
    if pose_code == "LEFT":
        cv2.rectangle(canvas, (12, ty1), (max(60, tx1 - 12), ty2), (0, 215, 255), 2)
        cv2.arrowedLine(
            canvas,
            (tx1 - 10, mid_y),
            (max(24, tx1 - 75), mid_y),
            (0, 215, 255),
            3,
            tipLength=0.35,
        )
    elif pose_code == "RIGHT":
        cv2.rectangle(canvas, (min(w_img - 60, tx2 + 12), ty1), (w_img - 12, ty2), (0, 215, 255), 2)
        cv2.arrowedLine(
            canvas,
            (tx2 + 10, mid_y),
            (min(w_img - 24, tx2 + 75), mid_y),
            (0, 215, 255),
            3,
            tipLength=0.35,
        )
    elif pose_code == "TILT":
        mid_x = (tx1 + tx2) // 2
        cv2.arrowedLine(
            canvas,
            (mid_x, ty1 + 25),
            (mid_x, max(20, ty1 - 20)),
            (0, 215, 255),
            2,
            tipLength=0.35,
        )
        cv2.arrowedLine(
            canvas,
            (mid_x, ty2 - 25),
            (mid_x, min(h_img - 20, ty2 + 20)),
            (0, 215, 255),
            2,
            tipLength=0.35,
        )

    # 3. Actual detected face rectangle (if found)
    if detected_area:
        try:
            fx = int(detected_area["x"])
            fy = int(detected_area["y"])
            fw = int(detected_area["w"])
            fh = int(detected_area["h"])
            if fw > 0 and fh > 0:
                box_color = (0, 220, 0) if captured else (0, 180, 255)
                cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), box_color, 2)
        except (KeyError, TypeError, ValueError):
            pass

    # 4. Top status banner & bottom pose instruction
    status_text = f"Sample {sample_num}/{total_samples} [{pose_code}]" + (" - CAPTURED" if captured else "")
    banner_color = (0, 220, 0) if captured else (255, 255, 255)
    cv2.putText(
        canvas,
        status_text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        banner_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        instruction,
        (16, h_img - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _write_guide_images(guide_img: np.ndarray, preview_dir: Path, sample_idx: int | None) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_dir / "latest_guide.jpg"), guide_img)
    if sample_idx is not None:
        cv2.imwrite(str(preview_dir / f"guide_{sample_idx:02d}.jpg"), guide_img)


def enroll_from_directory(student_id: str, images_dir: Path) -> Path:
    settings.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = settings.EMBEDDINGS_DIR.parent / "enroll_previews" / student_id
    vectors: list[np.ndarray] = []

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[SKIP] Unreadable image {img_path.name}")
            continue
        try:
            extracted = _extract_first_record(frame)
        except ValueError:
            extracted = None

        if extracted is not None:
            emb, area = extracted
            idx = len(vectors) + 1
            vectors.append(emb)
            crop_file = preview_dir / f"sample_{idx:02d}_{img_path.stem}.jpg"
            _save_face_crop(frame, area, crop_file)
            print(f"[OK] Embedded {img_path.name} -> crop saved to {crop_file}")
        else:
            print(f"[SKIP] No face detected in {img_path.name}")

    if not vectors:
        raise RuntimeError(f"No valid embeddings generated for {student_id}")

    out_path = settings.EMBEDDINGS_DIR / f"{student_id}.npy"
    np.save(out_path, np.stack(vectors, axis=0))
    print(f"Saved {len(vectors)} embeddings -> {out_path}")
    return out_path


def enroll_from_webcam(
    student_id: str,
    samples: int = 5,
    delay_sec: float = 1.5,
    live_preview: bool = True,
    preview_port: int = 8765,
) -> Path:
    settings.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = settings.EMBEDDINGS_DIR.parent / "enroll_previews" / student_id
    vectors: list[np.ndarray] = []

    preview_state = _EnrollPreviewState() if live_preview else None
    preview_server: ThreadingHTTPServer | None = None
    if preview_state is not None:
        preview_server = _start_enroll_preview_server(preview_state, host="127.0.0.1", port=preview_port)
        print(f"Live enrollment guide active at http://127.0.0.1:{preview_port}")

    print(
        f"Enrolling '{student_id}' ({samples} samples). "
        f"Visual guides & crops saved under '{preview_dir}' (Ctrl+C to abort)."
    )
    try:
        with CameraCapture(source=settings.CAMERA_SOURCE) as cam:
            while len(vectors) < samples:
                step_num = len(vectors) + 1
                pose_code, hint = POSE_STEPS[(step_num - 1) % len(POSE_STEPS)]
                print(f"[{step_num}/{samples}] {hint}...")

                frame = cam.grab_frame()
                if frame is None:
                    time.sleep(0.2)
                    continue

                try:
                    extracted = _extract_first_record(frame)
                except ValueError:
                    extracted = None

                if extracted is not None:
                    emb, area = extracted
                    vectors.append(emb)
                    crop_file = preview_dir / f"sample_{len(vectors):02d}.jpg"
                    _save_face_crop(frame, area, crop_file)
                    guide_img = _render_visual_guide(
                        frame=frame,
                        pose_code=pose_code,
                        instruction=hint,
                        sample_num=len(vectors),
                        total_samples=samples,
                        detected_area=area,
                        captured=True,
                    )
                    if preview_state is not None:
                        preview_state.set_frame(guide_img)
                    _write_guide_images(guide_img, preview_dir, sample_idx=len(vectors))
                    print(f"  Captured sample {len(vectors)}/{samples} -> {crop_file.name}")

                    # Hold the captured visual cue on screen during delay while keeping stream alive
                    deadline = time.monotonic() + delay_sec
                    while time.monotonic() < deadline:
                        if preview_state is not None:
                            preview_state.set_frame(guide_img)
                        time.sleep(0.1)
                else:
                    guide_img = _render_visual_guide(
                        frame=frame,
                        pose_code=pose_code,
                        instruction=f"{hint} (no face detected yet)",
                        sample_num=step_num,
                        total_samples=samples,
                        detected_area=None,
                        captured=False,
                    )
                    if preview_state is not None:
                        preview_state.set_frame(guide_img)
                    _write_guide_images(guide_img, preview_dir, sample_idx=None)
                    time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nEnrollment interrupted.")
    finally:
        if preview_server is not None:
            preview_server.shutdown()
            preview_server.server_close()

    if not vectors:
        raise RuntimeError(f"No face samples captured for {student_id}")

    out_path = settings.EMBEDDINGS_DIR / f"{student_id}.npy"
    np.save(out_path, np.stack(vectors, axis=0))
    print(f"Saved {len(vectors)} embeddings -> {out_path}")
    print(f"Visual guides & face crops saved under -> {preview_dir}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll student face embeddings")
    parser.add_argument("--student-id", required=True, help="Student ID or roll number")
    parser.add_argument("--from-dir", type=Path, help="Directory with student face images")
    parser.add_argument("--webcam", action="store_true", help="Capture samples from webcam")
    parser.add_argument("--samples", type=int, default=5, help="Webcam sample count")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay between captures (sec)")
    parser.add_argument("--no-preview", action="store_true", help="Disable browser live guide")
    parser.add_argument("--preview-port", type=int, default=8765, help="Preview HTTP port")
    args = parser.parse_args()

    if args.from_dir:
        enroll_from_directory(args.student_id, args.from_dir)
    elif args.webcam:
        enroll_from_webcam(
            args.student_id,
            samples=args.samples,
            delay_sec=args.delay,
            live_preview=not args.no_preview,
            preview_port=args.preview_port,
        )
    else:
        parser.error("Specify either --from-dir or --webcam")


if __name__ == "__main__":
    main()