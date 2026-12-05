from collections import defaultdict
from dataclasses import dataclass, field
from typing import TypedDict
import numpy as np
from app.config import settings
from app.vision.detector import FaceVisionService


class IntervalSummary(TypedDict):
    interval: int
    matched_count: int
    spoof_count: int


class AttendanceRecord(TypedDict):
    student_id: str
    intervals_seen: int
    total_intervals: int
    presence_ratio: float
    status: str


@dataclass
class AttendanceSession:
    enrolled_ids: list[str]
    vision: FaceVisionService
    total_intervals: int = 0
    spoof_alerts: int = 0
    hits: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_frame(self, frame: np.ndarray) -> IntervalSummary:
        self.total_intervals += 1
        seen_in_frame: set[str] = set()
        frame_spoofs = 0

        for face in self.vision.analyze_frame(frame):
            if not face.is_real:
                self.spoof_alerts += 1
                frame_spoofs += 1
                continue
            if face.student_id and face.student_id not in seen_in_frame:
                seen_in_frame.add(face.student_id)
                self.hits[face.student_id] += 1

        return {
            "interval": self.total_intervals,
            "matched_count": len(seen_in_frame),
            "spoof_count": frame_spoofs,
        }

    def finalize(self) -> list[AttendanceRecord]:
        report: list[AttendanceRecord] = []
        for sid in self.enrolled_ids:
            count = self.hits.get(sid, 0)
            ratio = (count / self.total_intervals) if self.total_intervals > 0 else 0.0

            if ratio >= settings.PRESENCE_RATIO_PRESENT:
                status = "PRESENT"
            elif ratio >= settings.PRESENCE_RATIO_LATE:
                status = "LATE"
            else:
                status = "ABSENT"

            report.append({
                "student_id": sid,
                "intervals_seen": count,
                "total_intervals": self.total_intervals,
                "presence_ratio": round(ratio, 3),
                "status": status,
            })
        return report

    def reset(self) -> None:
        self.total_intervals = 0
        self.spoof_alerts = 0
        self.hits.clear()