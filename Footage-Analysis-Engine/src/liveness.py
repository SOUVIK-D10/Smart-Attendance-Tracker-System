from __future__ import annotations

import math
import secrets
import time
from typing import Sequence


class LivenessChallenge:
    """Require a randomized horizontal head turn using 5-point face landmarks.

    Note: Active landmark challenges are not a certified anti-spoofing defense
    against pre-recorded video replays; pair with MiniFASNetV2 for passive spoof checks.
    """

    def __init__(
        self,
        center_samples: int = 8,
        turn_frames: int = 5,
        timeout_seconds: float = 15.0,
        verified_seconds: float = 3.0,
        turn_threshold: float = 0.18,
    ) -> None:
        if center_samples < 1:
            raise ValueError("center_samples must be >= 1")
        if turn_frames < 1:
            raise ValueError("turn_frames must be >= 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if verified_seconds < 0:
            raise ValueError("verified_seconds must be >= 0")
        if turn_threshold <= 0:
            raise ValueError("turn_threshold must be > 0")

        self.center_samples = center_samples
        self.turn_frames = turn_frames
        self.timeout_seconds = float(timeout_seconds)
        self.verified_seconds = float(verified_seconds)
        self.turn_threshold = float(turn_threshold)
        self.reset()

    def reset(self) -> None:
        self.state = "center"
        self.center_offsets: list[float] = []
        self.baseline: float | None = None
        self.direction: str | None = None
        self.turn_count = 0
        self.started_at: float | None = None
        self.verified_until: float | None = None

    @staticmethod
    def _nose_offset(face: Sequence[float]) -> float | None:
        if len(face) < 10:
            return None

        right_eye_x, right_eye_y = float(face[4]), float(face[5])
        left_eye_x, left_eye_y = float(face[6]), float(face[7])
        nose_x, _nose_y = float(face[8]), float(face[9])

        coords = (right_eye_x, right_eye_y, left_eye_x, left_eye_y, nose_x)
        if not all(math.isfinite(v) for v in coords):
            return None

        eye_distance = math.hypot(right_eye_x - left_eye_x, right_eye_y - left_eye_y)
        if eye_distance <= 1.0:
            return None

        eye_mid_x = (right_eye_x + left_eye_x) / 2.0
        return (nose_x - eye_mid_x) / eye_distance

    def update(self, face: Sequence[float], now: float | None = None) -> tuple[bool, str]:
        current_time = time.monotonic() if now is None else float(now)

        if self.state == "verified" and self.verified_until is not None:
            if current_time < self.verified_until:
                return True, "Liveness verified"
            self.reset()

        offset = self._nose_offset(face)
        if offset is None:
            self.reset()
            return False, "Face landmarks unavailable"

        if self.started_at is None:
            self.started_at = current_time
        elif (current_time - self.started_at) > self.timeout_seconds:
            self.reset()
            self.started_at = current_time
            return False, "Challenge timed out; hold still"

        if self.state == "center":
            self.center_offsets.append(offset)
            if len(self.center_offsets) < self.center_samples:
                return False, "Hold still to start liveness check"

            ordered = sorted(self.center_offsets)
            self.baseline = ordered[len(ordered) // 2]
            self.direction = secrets.choice(("left", "right"))
            self.state = "turn"
            self.turn_count = 0
            return False, f"Turn your head toward screen {self.direction}"

        if self.baseline is None or self.direction is None:
            self.reset()
            return False, "Challenge state reset; hold still"

        delta = offset - self.baseline
        turned = (
            delta <= -self.turn_threshold
            if self.direction == "left"
            else delta >= self.turn_threshold
        )
        self.turn_count = (self.turn_count + 1) if turned else 0

        if self.turn_count < self.turn_frames:
            return False, f"Turn your head toward screen {self.direction}"

        self.state = "verified"
        self.verified_until = current_time + self.verified_seconds
        self.started_at = None
        return True, "Liveness verified"