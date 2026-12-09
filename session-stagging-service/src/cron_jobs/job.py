from __future__ import annotations

import logging
import signal
import threading
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from ..config import Config, config as default_config
from ..database import init_db
from .stream_publisher import SegmentStreamPublisher

logging.basicConfig(level=default_config.log_level.upper())
logger = logging.getLogger(__name__)

PUBLISH_HOUR = 12
PUBLISH_MINUTE = 55
PUBLISH_TIMEZONE = ZoneInfo("Asia/Kolkata")
PUBLISH_SECOND = default_config.cron_interval_seconds;


def _run_publish_job(publisher: SegmentStreamPublisher) -> None:
    logger.info("Running scheduled segment publish job...")
    try:
        published = publisher.run_once()
        logger.info("Scheduled segment publish job finished; dispatched %d segment(s).", published)
    except Exception:
        logger.exception("Scheduled segment publish job failed.")


def start_daily_scheduler() -> None:
    init_db()
    publisher = SegmentStreamPublisher(cfg=default_config)

    scheduler = BackgroundScheduler(timezone=PUBLISH_TIMEZONE)
    trigger = CronTrigger(
        hour=PUBLISH_HOUR,
        minute=PUBLISH_MINUTE,
        second=0,
        timezone=PUBLISH_TIMEZONE,
    )

    scheduler.add_job(
        _run_publish_job,
        trigger=trigger,
        args=[publisher],
        id="daily_segment_stream_publish",
        name="Daily 18:00 Redis Stream Segment Publisher",
        replace_existing=True,
        misfire_grace_time=300,
        coalesce=True,
        max_instances=1,
    )

    stop_event = threading.Event()

    def _shutdown(signum, _frame) -> None:
        logger.info("Received signal %s; shutting down scheduler...", signum)
        stop_event.set()
        if scheduler.running:
            scheduler.shutdown(wait=True)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        "Scheduler started; daily publish set for %02d:%02d (%s).",
        PUBLISH_HOUR,
        PUBLISH_MINUTE,
        PUBLISH_TIMEZONE.key,
    )

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler exited.")

def create_daily_publisher_scheduler(
    cfg: Config = default_config,
    publisher: SegmentStreamPublisher | None = None,
    hour: int = PUBLISH_HOUR,
    minute: int = PUBLISH_MINUTE,
    second: int = PUBLISH_SECOND,
    timezone: ZoneInfo = PUBLISH_TIMEZONE,
) -> BackgroundScheduler:
    pub = publisher or SegmentStreamPublisher(cfg=cfg)
    scheduler = BackgroundScheduler(timezone=timezone)
    trigger = CronTrigger(hour=hour, minute=minute, second=second, timezone=timezone)

    scheduler.add_job(
        _run_publish_job,
        trigger=trigger,
        args=[pub],
        id="daily_segment_stream_publish",
        name="Daily 18:00 Redis Stream Segment Publisher",
        replace_existing=True,
        misfire_grace_time=300,
        coalesce=True,
        max_instances=1,
    )
    return scheduler


if __name__ == "__main__":
    start_daily_scheduler()