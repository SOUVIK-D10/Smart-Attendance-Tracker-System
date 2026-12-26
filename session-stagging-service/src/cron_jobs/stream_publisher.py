from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

import redis
from redis.typing import EncodableT, FieldT
from sqlalchemy import delete, select

from ..config import Config, config as default_config
from ..database import get_db_session
from ..video_recorder.datamodels import VideoSegment

logger = logging.getLogger(__name__)


def _parse_iso_utc(value: str | datetime) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SegmentStreamPublisher:
    """Triggered externally to pull finalized segments, push to Redis Stream, and clean DB rows."""

    def __init__(
        self,
        cfg: Config = default_config,
        redis_client: redis.Redis | None = None,
        stream_key: str = default_config.stream_name,
        min_age_seconds: float = 5.0,
        batch_size: int = 50,
        delete_db_rows_after_publish: bool = True,
    ) -> None:
        self.cfg = cfg
        self.stream_key = stream_key
        self.min_age_seconds = max(0.0, min_age_seconds)
        self.batch_size = max(1, batch_size)
        self.delete_db_rows_after_publish = delete_db_rows_after_publish
        self.redis = redis_client or redis.Redis.from_url(
            getattr(cfg, "redis_url", "redis://localhost:6379/0"),
            decode_responses=True,
        )

    def _to_stream_fields(self, segment: VideoSegment) -> dict[FieldT,EncodableT ]:
        payload: dict[FieldT,EncodableT ] = {
            "segment_id": str(segment.id),
            "device_id": str(segment.stream_id),
            "platform": str(segment.platform),
            "source_uri": str(segment.source_uri),
            "file_path": str(segment.file_path),
            "started_at": str(segment.started_at),
            "ended_at": str(segment.ended_at),
            "duration_sec": str(segment.duration_sec),
            "frame_count": str(segment.frame_count),
            "fps": str(segment.fps),
            "width": str(segment.width),
            "height": str(segment.height),
            "file_size_bytes": str(segment.file_size_bytes),
            "published_at": datetime.now(timezone.utc).isoformat(),
        }
        return payload

    def run_once(self) -> int:
        now_utc = datetime.now(timezone.utc)
        cutoff_dt = now_utc - timedelta(seconds=self.min_age_seconds)
        published_ids: list[int] = []

        with get_db_session() as session:
            stmt = select(VideoSegment).order_by(VideoSegment.id.asc()).limit(self.batch_size * 2)
            rows = session.scalars(stmt).all()
            eligible = [
                row for row in rows if _parse_iso_utc(row.ended_at) <= cutoff_dt
            ][: self.batch_size]

        if not eligible:
            return 0

        for segment in eligible:
            entry_id = self.redis.xadd(self.stream_key, self._to_stream_fields(segment))
            published_ids.append(segment.id)
            logger.info(
                "Published segment id=%s file=%s -> stream=%s (entry_id=%s)",
                segment.id,
                segment.file_path,
                self.stream_key,
                entry_id,
            )

        if published_ids and self.delete_db_rows_after_publish:
            with get_db_session() as session:
                session.execute(delete(VideoSegment).where(VideoSegment.id.in_(published_ids)))
            logger.info("Deleted %d published segment row(s) from database.", len(published_ids))

        return len(published_ids)