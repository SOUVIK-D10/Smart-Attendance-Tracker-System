from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
import cv2

from ..config import Config, PROJECT_ROOT, config as default_config
from .datamodels import VideoSegment
from .storage_service import StorageService

logger = logging.getLogger(__name__)


def _resolve_storage_dir(raw_dir: str) -> Path:
    path = Path(raw_dir)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _safe_device_id(device_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in device_id)


def _build_segment_path(storage_path: Path, safe_id: str, started_dt: datetime, ext: str) -> Path:
    stamp = started_dt.strftime("%Y%m%d_%H%M%S_%f")
    return storage_path / safe_id / f"{safe_id}_{stamp}.{ext}"


def _persist_segment(
    *,
    storage_service: StorageService,
    device_id: str,
    platform: str,
    source_uri: str,
    output_file: Path,
    started_dt: datetime,
    ended_dt: datetime,
    start_mono: float,
    end_mono: float,
    frame_count: int,
    width: int,
    height: int,
    fallback_fps: float,
) -> None:
    if frame_count <= 0 or not output_file.exists():
        output_file.unlink(missing_ok=True)
        logger.warning("[%s] Discarded empty segment: %s", device_id, output_file)
        return

    elapsed_sec = max(end_mono - start_mono, 0.001)
    duration_sec = max((ended_dt - started_dt).total_seconds(), 0.001)
    measured_fps = frame_count / elapsed_sec
    if measured_fps > 0:
        final_fps = max(1.0, min(measured_fps, 120.0))
    else:
        final_fps = fallback_fps
    file_size_bytes = output_file.stat().st_size

    segment = VideoSegment(
        stream_id=device_id,
        platform=platform,
        source_uri=source_uri,
        file_path=str(output_file),
        started_at=started_dt.isoformat(),
        ended_at=ended_dt.isoformat(),
        duration_sec=duration_sec,
        frame_count=frame_count,
        fps=final_fps,
        width=width,
        height=height,
        file_size_bytes=file_size_bytes,
    )

    segment_id = storage_service.save_metadata(segment)
    if segment_id is not None:
        logger.info(
            "[%s] Saved segment id=%s file=%s frames=%d fps=%.2f size=%d bytes",
            device_id,
            segment_id,
            output_file.name,
            frame_count,
            final_fps,
            file_size_bytes,
        )


@dataclass
class CameraSpec:
    device_id: str
    platform: str
    source_url: str
    segment_seconds: float | None = None


class CameraRecorder:
    """Dedicated rolling recorder instance for a single camera/device."""

    def __init__(
        self,
        spec: CameraSpec,
        cfg: Config = default_config,
        storage_service: StorageService | None = None,
    ) -> None:
        self.spec = spec
        self.cfg = cfg
        self.storage_service = storage_service or StorageService()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.started_at = datetime.now(timezone.utc)

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run_loop,
            name=f"cam-{self.spec.device_id}",
            daemon=True,
        )
        self.thread.start()
        logger.info(
            "[%s] Camera worker started (platform=%s, source=%s)",
            self.spec.device_id,
            self.spec.platform,
            self.spec.source_url,
        )

    def stop(self, timeout: float = 10.0) -> None:
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=timeout)
        if self.thread is not None and self.thread.is_alive():
            logger.warning("[%s] Camera worker still stopping after %.1fs", self.spec.device_id, timeout)
        else:
            logger.info("[%s] Camera worker stopped", self.spec.device_id)

    @property
    def is_alive(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    @property
    def state(self) -> str:
        if self.is_alive:
            return "stopping" if self.stop_event.is_set() else "running"
        return "stopped"

    def _run_loop(self) -> None:
        storage_path = _resolve_storage_dir(self.cfg.storage_dir)
        safe_id = _safe_device_id(self.spec.device_id)
        device_dir = storage_path / safe_id
        device_dir.mkdir(parents=True, exist_ok=True)

        ext = self.cfg.ext.lstrip(".") or "mp4"
        fourcc_code = cv2.VideoWriter.fourcc(*self.cfg.fourcc[:4].ljust(4))
        fps_for_writer = self.cfg.fallback_fps if self.cfg.fallback_fps > 0 else 30.0
        reconnect_delay = max(0.0, self.cfg.reconnect_delay)
        max_retries = getattr(self.cfg, "reconnect_retries_max", None)
        seg_seconds = (
            self.spec.segment_seconds
            if self.spec.segment_seconds is not None and self.spec.segment_seconds > 0
            else self.cfg.segment_seconds
        )

        raw_src = self.spec.source_url.strip()
        source_arg: int | str = int(raw_src) if raw_src.isdigit() else raw_src

        retries = 0
        while not self.stop_event.is_set():
            cap = cv2.VideoCapture(source_arg)
            if not cap.isOpened():
                cap.release()
                if not self._wait_or_stop(reconnect_delay, retries, max_retries, "open"):
                    break
                retries += 1
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            stream_lost = False
            wrote_any_frame = False
            try:
                while not self.stop_event.is_set():
                    writer: cv2.VideoWriter | None = None
                    output_file: Path | None = None
                    started_dt: datetime | None = None
                    start_mono: float = 0.0
                    frame_count = 0
                    width = 0
                    height = 0
                    segment_stream_lost = False

                    try:
                        while not self.stop_event.is_set():
                            if writer is not None and (time.monotonic() - start_mono) >= seg_seconds:
                                break

                            ret, frame = cap.read()
                            if not ret or frame is None:
                                logger.warning("[%s] Frame read failed; reconnecting...", self.spec.device_id)
                                segment_stream_lost = True
                                break

                            if writer is None:
                                if not device_dir.exists():
                                    device_dir.mkdir(parents=True, exist_ok=True)
                                started_dt = datetime.now(timezone.utc)
                                start_mono = time.monotonic()
                                output_file = _build_segment_path(storage_path, safe_id, started_dt, ext)
                                height, width = frame.shape[:2]
                                writer = cv2.VideoWriter(
                                    str(output_file),
                                    fourcc_code,
                                    fps_for_writer,
                                    (width, height),
                                )
                                if not writer.isOpened():
                                    raise RuntimeError(f"Failed to open VideoWriter for {output_file}")

                            writer.write(frame)
                            frame_count += 1
                            wrote_any_frame = True
                    except Exception:
                        logger.exception("[%s] Error during segment recording; will retry", self.spec.device_id)
                        stream_lost = True
                        break
                    finally:
                        end_mono = time.monotonic()
                        ended_dt = datetime.now(timezone.utc)
                        if writer is not None:
                            writer.release()

                    if output_file is not None and started_dt is not None:
                        _persist_segment(
                            storage_service=self.storage_service,
                            device_id=self.spec.device_id,
                            platform=self.spec.platform,
                            source_uri=self.spec.source_url,
                            output_file=output_file,
                            started_dt=started_dt,
                            ended_dt=ended_dt,
                            start_mono=start_mono,
                            end_mono=end_mono,
                            frame_count=frame_count,
                            width=width,
                            height=height,
                            fallback_fps=fps_for_writer,
                        )

                    if segment_stream_lost:
                        stream_lost = True
                        break
            finally:
                cap.release()

            if wrote_any_frame:
                retries = 0

            if self.stop_event.is_set():
                break

            if stream_lost:
                if not self._wait_or_stop(reconnect_delay, retries, max_retries, "reconnect"):
                    break
                retries += 1

    def _wait_or_stop(
        self,
        delay: float,
        retries: int,
        max_retries: int | None,
        reason: str,
    ) -> bool:
        if max_retries is not None and max_retries >= 0 and retries >= max_retries:
            logger.error(
                "[%s] Max reconnect retries (%d) reached after %s failure; stopping worker",
                self.spec.device_id,
                max_retries,
                reason,
            )
            return False

        next_attempt = retries + 1
        limit_str = str(max_retries) if max_retries is not None and max_retries >= 0 else "inf"
        logger.warning(
            "[%s] %s retry %d/%s in %.1fs",
            self.spec.device_id,
            reason.capitalize(),
            next_attempt,
            limit_str,
            delay,
        )
        if delay > 0 and self.stop_event.wait(delay):
            return False
        return not self.stop_event.is_set()


class CameraManager:
    """Registry and lifecycle controller for up to N camera worker instances."""

    def __init__(
        self,
        cfg: Config = default_config,
        storage_service: StorageService | None = None,
    ) -> None:
        self.cfg = cfg
        self.storage_service = storage_service or StorageService()
        self._lock = threading.Lock()
        self._cameras: dict[str, CameraRecorder] = {}
        self._draining: set[CameraRecorder] = set()

    def _cleanup_finished_draining_locked(self) -> None:
        self._draining = {r for r in self._draining if r.is_alive}

    def upsert_and_start(self, spec: CameraSpec) -> tuple[CameraRecorder, str]:
        existing: CameraRecorder | None = None
        with self._lock:
            self._cleanup_finished_draining_locked()
            current = self._cameras.get(spec.device_id)
            if current is not None:
                same_source = current.spec.source_url == spec.source_url
                same_platform = current.spec.platform == spec.platform
                if current.is_alive and same_source and same_platform:
                    return current, "already_running"
                current.stop_event.set()
                self._draining.add(current)
                del self._cameras[spec.device_id]
                existing = current

            recorder = CameraRecorder(
                spec=spec,
                cfg=self.cfg,
                storage_service=self.storage_service,
            )
            self._cameras[spec.device_id] = recorder
            recorder.start()

        if existing is not None:
            existing.stop(timeout=5.0)
            with self._lock:
                self._cleanup_finished_draining_locked()

        return recorder, "started"

    def stop_camera(self, device_id: str) -> bool:
        with self._lock:
            self._cleanup_finished_draining_locked()
            recorder = self._cameras.pop(device_id, None)
            if recorder is not None:
                recorder.stop_event.set()
                self._draining.add(recorder)
        if recorder is None:
            return False
        recorder.stop()
        with self._lock:
            self._cleanup_finished_draining_locked()
        return True

    def stop_all(self) -> None:
        with self._lock:
            recorders = list(self._cameras.values()) + list(self._draining)
            self._cameras.clear()
            self._draining.clear()
        for recorder in recorders:
            recorder.stop_event.set()
        for recorder in recorders:
            recorder.stop()

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._cameras.values() if r.is_alive)

    def draining_count(self) -> int:
        with self._lock:
            self._cleanup_finished_draining_locked()
            return len(self._draining)

    def list_statuses(self) -> list[dict[str, object]]:
        with self._lock:
            self._cleanup_finished_draining_locked()
            active_items = list(self._cameras.values())
            draining_items = list(self._draining)

        statuses: list[dict[str, object]] = [
            {
                "device_id": r.spec.device_id,
                "platform": r.spec.platform,
                "source_url": r.spec.source_url,
                "running": r.is_alive,
                "draining": False,
                "state": r.state,
                "started_at": r.started_at.isoformat(),
            }
            for r in active_items
        ]
        statuses.extend(
            {
                "device_id": r.spec.device_id,
                "platform": r.spec.platform,
                "source_url": r.spec.source_url,
                "running": r.is_alive,
                "draining": True,
                "state": r.state,
                "started_at": r.started_at.isoformat(),
            }
            for r in draining_items
        )
        return statuses