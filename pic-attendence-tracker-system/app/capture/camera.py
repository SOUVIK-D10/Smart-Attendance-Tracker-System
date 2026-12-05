import time
from typing import Iterator
import cv2
import numpy as np
from app.config import settings


class CameraCapture:
    """Manages camera/video stream lifecycle and safe frame acquisition."""

    def __init__(self, source: int | str | None = None) -> None:
        self.source: int | str = settings.CAMERA_SOURCE if source is None else source
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera source: {self.source}")
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def grab_frame(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            self.open()
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def iter_intervals(
        self,
        interval_sec: int | None = None,
        duration_sec: float | None = None,
    ) -> Iterator[np.ndarray]:
        """Yields frames at a fixed interval until duration expires or interrupted."""
        step = settings.CAPTURE_INTERVAL_SEC if interval_sec is None else interval_sec
        start_time = time.monotonic()

        self.open()
        try:
            while True:
                if duration_sec is not None and (time.monotonic() - start_time) >= duration_sec:
                    break

                frame = self.grab_frame()
                if frame is not None:
                    yield frame
                else:
                    print(f"Warning: Failed to grab frame from source '{self.source}'.")

                time.sleep(step)
        finally:
            self.close()

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()