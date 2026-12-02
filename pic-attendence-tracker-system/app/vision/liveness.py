from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np


@dataclass
class LivenessResult:
    is_live: bool
    reason: str
    motion_score: float
    sharpness_score: float


class TemporalLivenessDetector:
    """
    Lightweight anti-spoofing helper using inter-interval face motion/scale
    variance and Laplacian sharpness on the detected face crop.
    """

    def __init__(
        self,
        history_size: int = 6,
        min_motion_px: float = 1.5,
        min_sharpness: float = 12.0,
        min_samples_for_motion: int = 2,
    ) -> None:
        self.history_size = history_size
        self.min_motion_px = min_motion_px
        self.min_sharpness = min_sharpness
        self.min_samples_for_motion = min_samples_for_motion
        self._centers: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.history_size)
        )

    @staticmethod
    def _face_center(area: dict[str, Any]) -> tuple[float, float] | None:
        try:
            x = float(area["x"])
            y = float(area["y"])
            w = float(area["w"])
            h = float(area["h"])
            if w <= 0 or h <= 0:
                return None
            return (x + w / 2.0, y + h / 2.0)
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _crop_sharpness(frame: np.ndarray, area: dict[str, Any]) -> float:
        try:
            h_img, w_img = frame.shape[:2]
            x1 = max(0, int(area["x"]))
            y1 = max(0, int(area["y"]))
            x2 = min(w_img, int(area["x"] + area["w"]))
            y2 = min(h_img, int(area["y"] + area["h"]))
            if x2 <= x1 or y2 <= y1:
                return 0.0
            crop = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            return float(lap.var())
        except (KeyError, TypeError, ValueError, cv2.error):
            return 0.0

    def evaluate(
        self,
        track_key: str,
        frame: np.ndarray,
        facial_area: dict[str, Any],
    ) -> LivenessResult:
        sharpness = self._crop_sharpness(frame, facial_area)
        if sharpness < self.min_sharpness:
            return LivenessResult(
                is_live=False,
                reason=f"low_sharpness({sharpness:.1f}<{self.min_sharpness})",
                motion_score=0.0,
                sharpness_score=round(sharpness, 2),
            )

        center = self._face_center(facial_area)
        if center is None:
            return LivenessResult(
                is_live=True,
                reason="missing_bbox_fallback",
                motion_score=0.0,
                sharpness_score=round(sharpness, 2),
            )

        history = self._centers[track_key]
        history.append(center)

        if len(history) < self.min_samples_for_motion:
            return LivenessResult(
                is_live=True,
                reason="insufficient_history",
                motion_score=0.0,
                sharpness_score=round(sharpness, 2),
            )

        pts = np.array(history, dtype=np.float32)
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        motion = float(np.mean(diffs))

        if motion < self.min_motion_px:
            return LivenessResult(
                is_live=False,
                reason=f"static_motion({motion:.1f}px<{self.min_motion_px}px)",
                motion_score=round(motion, 2),
                sharpness_score=round(sharpness, 2),
            )

        return LivenessResult(
            is_live=True,
            reason="ok",
            motion_score=round(motion, 2),
            sharpness_score=round(sharpness, 2),
        )

    def reset(self) -> None:
        self._centers.clear()