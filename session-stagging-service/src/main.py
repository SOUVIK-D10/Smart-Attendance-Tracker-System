from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
import uvicorn
from .config import config
from .database import init_db
from .video_recorder.datamodels import RegisterDeviceRequest
from .video_recorder.recorder import CameraManager, CameraSpec

logging.basicConfig(level=config.log_level.upper())
logger = logging.getLogger(__name__)

camera_manager = CameraManager(cfg=config)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing database...")
    init_db()
    try:
        yield
    finally:
        logger.info("Shutting down all camera recorders...")
        camera_manager.stop_all()


app = FastAPI(title=config.app_name, lifespan=lifespan)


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
        host=config.app_host,
        port=config.app_port,
        reload=config.app_reload,
        log_level=config.log_level,
    )