from __future__ import annotations

import logging
from pathlib import Path

from ..database import get_db_session
from .datamodels import VideoSegment

logger = logging.getLogger(__name__)


class StorageService:
    """Thread-safe persistence helper for VideoSegment metadata and files."""

    def save_metadata(self, segment: VideoSegment) -> int | None:
        try:
            with get_db_session() as session:
                session.add(segment)
                session.flush()
                segment_id = segment.id
            logger.info("Stored metadata for segment id=%s path=%s", segment_id, segment.file_path)
            return segment_id
        except Exception:
            logger.exception("Failed to store metadata for segment path=%s", segment.file_path)
            return None

    def _write_bytes(self, file_path: str | Path, data: bytes) -> Path | None:
        target = Path(file_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            logger.info("Wrote %d bytes to %s", len(data), target)
            return target
        except Exception:
            logger.exception("Failed to write file to %s", target)
            return None

    def store_segment(self, segment: VideoSegment, file_data: bytes | None = None) -> int | None:
        if file_data is not None:
            written = self._write_bytes(segment.file_path, file_data)
            if written is None:
                return None
            segment.file_path = str(written)
            segment.file_size_bytes = written.stat().st_size

        return self.save_metadata(segment)