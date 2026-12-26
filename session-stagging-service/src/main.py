from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
import uvicorn
from .config import config as default_config
from .database import init_db
from .video_recorder.datamodels import RegisterDeviceRequest
from .video_recorder.recorder import CameraManager, CameraSpec
from .cron_jobs.job import create_daily_publisher_scheduler

logging.basicConfig(level=default_config.log_level.upper())
logger = logging.getLogger(__name__)

camera_manager = CameraManager(cfg=default_config)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing database...")
    init_db()
    bg_job = create_daily_publisher_scheduler()
    bg_job.start()
    logger.info("Background scheduler started for daily 18:00 segment publish.")
    try:
        yield
    finally:
        logger.info("Shutting down background scheduler...")
        if bg_job.running:
            bg_job.shutdown(wait= not default_config.app_debug)
        logger.info("Shutting down all camera recorders...")
        camera_manager.stop_all()


app = FastAPI(title=default_config.app_name, lifespan=lifespan)


@app.post("/register-device", status_code=202)
async def register_device(request: RegisterDeviceRequest):
    spec = CameraSpec(
        device_id=request.device_id,
        platform=request.platform,
        source_url=request.source_url,
        segment_seconds=request.segment_seconds,  # optional field on request
    )
    _, status = camera_manager.upsert_and_start(spec)
    logger.info(
        "Device %s (%s) -> %s | active_cameras=%d",
        request.device_id,
        request.platform,
        status,
        camera_manager.active_count(),
    )
    return {
        "status": status,
        "device_id": request.device_id,
        "platform": request.platform,
        "source_url": request.source_url,
        "active_cameras": camera_manager.active_count(),
    }


@app.get("/cameras")
async def list_cameras():
    return {"active_cameras": camera_manager.active_count(), "cameras": camera_manager.list_statuses()}


if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host=default_config.app_host,
        port=default_config.app_port,
        reload=default_config.app_reload,
        log_level=default_config.log_level,
        workers=1
    )