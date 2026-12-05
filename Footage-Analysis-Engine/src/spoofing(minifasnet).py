from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    return (exp_vals / denom).astype(np.float32)


class MiniFASNetONNXDetector:
    """ONNX Runtime runner for 2.7_80x80_MiniFASNetV2.onnx anti-spoofing."""

    def __init__(
        self,
        model_path: str | Path,
        live_class_idx: int = 1,
        default_scale: float = 2.7,
        providers: Sequence[str] | None = None,
    ) -> None:
        if live_class_idx < 0:
            raise ValueError("live_class_idx must be >= 0")
        if not math.isfinite(default_scale) or default_scale <= 0.0:
            raise ValueError("default_scale must be a positive finite number")

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"MiniFASNet ONNX model not found: {path}")

        available = ort.get_available_providers()
        if providers is None:
            sess_providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
        else:
            sess_providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(path), providers=sess_providers)
        inputs = self.session.get_inputs()
        if not inputs:
            raise ValueError(f"MiniFASNet ONNX model has no inputs: {path}")
        self.input_name = inputs[0].name
        self.live_class_idx = int(live_class_idx)
        self.default_scale = float(default_scale)

    def _crop_scaled_patch(
        self, frame: np.ndarray, face_box: Sequence[float], scale: float
    ) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return None
        if len(face_box) < 4:
            return None

        vals = [float(v) for v in face_box[:4]]
        if not all(math.isfinite(v) for v in vals):
            return None
        x, y, width, height = vals
        if width <= 0.0 or height <= 0.0:
            return None

        frame_h, frame_w = frame.shape[:2]
        max_x = frame_w - 1
        max_y = frame_h - 1
        if max_x <= 0 or max_y <= 0:
            return None

        eff_scale = min(max_y / height, max_x / width, scale)
        if not math.isfinite(eff_scale) or eff_scale <= 0.0:
            return None

        cx = x + width / 2.0
        cy = y + height / 2.0
        half_w = (width * eff_scale) / 2.0
        half_h = (height * eff_scale) / 2.0

        left = int(round(cx - half_w))
        top = int(round(cy - half_h))
        right = int(round(cx + half_w))
        bottom = int(round(cy + half_h))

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
            return None

        patch = frame[top : bottom + 1, left : right + 1]
        if patch.size == 0:
            return None

        resized = cv2.resize(patch, (80, 80), interpolation=cv2.INTER_LINEAR)
        # Keep values in [0, 255] as float32 in NCHW layout: (1, 3, 80, 80)
        chw = np.transpose(resized, (2, 0, 1)).astype(np.float32)
        return np.ascontiguousarray(chw[np.newaxis, ...])

    def predict_live_score(
        self, frame: np.ndarray, face_box: Sequence[float], scale: float | None = None
    ) -> float:
        target_scale = self.default_scale if scale is None else float(scale)
        if not math.isfinite(target_scale) or target_scale <= 0.0:
            raise ValueError("scale must be a positive finite number")

        blob = self._crop_scaled_patch(frame, face_box, target_scale)
        if blob is None:
            return 0.0

        outputs = self.session.run(None, {self.input_name: blob})
        if not outputs:
            raise RuntimeError("MiniFASNet ONNX session returned no outputs")

        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.size == 0 or not np.isfinite(logits).all():
            return 0.0

        probs = _softmax(logits)
        row = probs[0] if probs.ndim > 1 else probs.reshape(-1)

        if self.live_class_idx >= row.shape[0]:
            raise IndexError(
                f"live_class_idx={self.live_class_idx} out of range for {row.shape[0]} classes"
            )

        score = float(row[self.live_class_idx])
        return score if math.isfinite(score) else 0.0