from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from deepface import DeepFace
from app.config import settings
from app.vision.liveness import TemporalLivenessDetector


@dataclass
class DetectedFace:
    student_id: str | None
    distance: float | None
    is_real: bool
    facial_area: dict[str, Any]


class FaceVisionService:
    def __init__(
        self,
        roster: dict[str, list[np.ndarray]],
        liveness_detector: TemporalLivenessDetector | None = None,
    ):
        """roster maps student_id -> list of normalized embedding vectors."""
        self.roster = roster
        self.liveness_detector = liveness_detector or TemporalLivenessDetector()
        self._frame_counter = 0

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 1.0
        return float(1.0 - (np.dot(a, b) / denom))

    @staticmethod
    def _iter_records(results: Any) -> list[dict[str, Any]]:
        if not isinstance(results, list) or not results:
            return []
        records: list[Any] = results[0] if isinstance(results[0], list) else results
        return [r for r in records if isinstance(r, dict) and "embedding" in r]

    @staticmethod
    def _fallback_track_key(area: dict[str, Any], index: int) -> str:
        try:
            cx = float(area["x"]) + float(area["w"]) / 2.0
            cy = float(area["y"]) + float(area["h"]) / 2.0
            return f"cell_{int(cx) // 80}_{int(cy) // 80}"
        except (KeyError, TypeError, ValueError):
            return f"face_{index}"

    @staticmethod
    def _draw_face_box(
        canvas: np.ndarray,
        area: dict[str, Any],
        label: str,
        color_bgr: tuple[int, int, int],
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

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color_bgr, 2)
        text_y = max(20, y - 8)
        cv2.putText(
            canvas,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color_bgr,
            2,
            cv2.LINE_AA,
        )

    def analyze_frame(self, frame: np.ndarray) -> list[DetectedFace]:
        self._frame_counter += 1
        debug_enabled = bool(getattr(settings, "DEBUG_ANNOTATE", False))
        debug_canvas = frame.copy() if debug_enabled else None
        overlays: list[tuple[dict[str, Any], str, tuple[int, int, int]]] = []

        results = DeepFace.represent(
            img_path=frame,
            model_name=settings.MODEL_NAME,
            detector_backend=settings.DETECTOR_BACKEND,
            enforce_detection=False,
            anti_spoofing=settings.ANTI_SPOOFING,
        )

        detections: list[DetectedFace] = []
        for idx, item in enumerate(self._iter_records(results)):
            emb = np.array(item["embedding"], dtype=np.float32)
            is_real = bool(item.get("is_real", True))
            raw_area = item.get("facial_area")
            area = raw_area if isinstance(raw_area, dict) else {}

            if not is_real:
                detections.append(DetectedFace(None, None, False, area))
                overlays.append((area, "SPOOF(backend)", (0, 0, 255)))
                continue

            best_id: str | None = None
            best_dist = float("inf")

            for student_id, ref_vectors in self.roster.items():
                for ref in ref_vectors:
                    dist = self._cosine_distance(emb, ref)
                    if dist < best_dist:
                        best_dist = dist
                        best_id = student_id

            dist_str = f"{best_dist:.3f}" if best_id is not None else "N/A"
            matched_id = (
                best_id
                if (best_id is not None and best_dist <= settings.DISTANCE_THRESHOLD)
                else None
            )

            # Use temporal liveness when DeepFace's built-in anti-spoofing is disabled
            if not settings.ANTI_SPOOFING:
                track_key = best_id or self._fallback_track_key(area, idx)
                liveness = self.liveness_detector.evaluate(
                    track_key=track_key,
                    frame=frame,
                    facial_area=area,
                )
                if not liveness.is_live:
                    print(
                        f"[Liveness blocked] key={track_key} "
                        f"reason={liveness.reason} dist={dist_str}"
                    )
                    detections.append(DetectedFace(None, None, False, area))
                    overlays.append(
                        (
                            area,
                            f"SPOOF:{liveness.reason} d={dist_str}",
                            (0, 0, 255),
                        )
                    )
                    continue

            if matched_id is not None:
                detections.append(DetectedFace(matched_id, best_dist, True, area))
                overlays.append((area, f"MATCH:{matched_id} d={dist_str}", (0, 200, 0)))
            else:
                detections.append(
                    DetectedFace(
                        None,
                        best_dist if best_id is not None else None,
                        True,
                        area,
                    )
                )
                cand = best_id or "NONE"
                overlays.append((area, f"UNK(best={cand}) d={dist_str}", (0, 215, 255)))

        if debug_enabled and debug_canvas is not None and overlays:
            for area, label, color_bgr in overlays:
                self._draw_face_box(debug_canvas, area, label, color_bgr)
            debug_dir: Path = settings.LOGS_DIR.parent / "debug_frames"
            debug_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = debug_dir / f"frame_{self._frame_counter:04d}_{stamp}.jpg"
            cv2.imwrite(str(out_path), debug_canvas)

        return detections

    def reset(self) -> None:
        self.liveness_detector.reset()
        self._frame_counter = 0