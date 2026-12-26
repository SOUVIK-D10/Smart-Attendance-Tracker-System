from datetime import datetime, timezone
from sqlalchemy import DateTime, Float, Integer, String, select
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from pydantic import BaseModel


from ..database import Base, get_db_session


class VideoSegment(Base): # Metadata model for video segments
    __tablename__ = "video_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stream_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    platform: Mapped[str] = mapped_column(String(50), nullable=False)
    source_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    started_at: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    ended_at: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class RegisterDeviceRequest(BaseModel):
    device_id: str
    platform: str
    class_id: str
    source_url: str
    segment_seconds: float | None = None