"""Persistent database-backed background job queue for model training.

Jobs survive page refreshes and are safely recovered after a server restart.
"""
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from app.core.database import Experiment, TrainingJob, get_session_factory

logger = logging.getLogger(__name__)

_stop_event = threading.Event()
_wake_event = threading.Event()
_worker_thread: Optional[threading.Thread] = None
_runner_fn: Optional[Callable[[int, bool, Optional[int]], None]] = None
_lock = threading.Lock()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def set_job_runner(fn: Callable[[int, bool, Optional[int]], None]) -> None:
    """Register the function that executes one training job."""
    global _runner_fn
    _runner_fn = fn


def recover_interrupted_jobs() -> int:
    """Mark any jobs left in 'running' from a crashed/restarted server as failed."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    recovered = 0
    try:
        stale = db.query(TrainingJob).filter(TrainingJob.status == "running").all()
        for job in stale:
            job.status = "failed"
            job.error_message = "The server restarted while training was running. Click Retry to run it again."
            job.finished_at = _utcnow()
            exp = db.query(Experiment).filter(Experiment.id == job.experiment_id).first()
            if exp and exp.status == "training":
                exp.status = "failed"
                exp.error_message = job.error_message
            recovered += 1
        if recovered:
            db.commit()
            logger.warning("Recovered %d interrupted training job(s) after restart.", recovered)
        queued_count = db.query(TrainingJob).filter(TrainingJob.status == "queued").count()
        if queued_count:
            logger.info("Found %d queued training job(s) ready to resume.", queued_count)
    except Exception as exc:
        logger.warning("Could not recover interrupted jobs: %s", exc)
    finally:
        db.close()
    return recovered


def enqueue_job(
    db,
    owner_id: int,
    experiment_id: int,
    fast_demo: bool = False,
    seed: Optional[int] = None,
) -> TrainingJob:
    """Insert a persistent queued training job and wake the worker thread."""
    job = TrainingJob(
        owner_id=owner_id,
        experiment_id=experiment_id,
        status="queued",
        fast_demo=bool(fast_demo),
        seed=seed,
        created_at=_utcnow(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    wake_worker()
    return job


def _process_one_job() -> bool:
    if _runner_fn is None:
        return False

    SessionLocal = get_session_factory()
    db = SessionLocal()
    job_id = None
    exp_id = None
    fast_demo = False
    seed = None
    try:
        job = (
            db.query(TrainingJob)
            .filter(TrainingJob.status == "queued")
            .order_by(TrainingJob.id.asc())
            .first()
        )
        if not job:
            return False
        job.status = "running"
        job.started_at = _utcnow()
        job.attempts = (job.attempts or 0) + 1
        job_id = job.id
        exp_id = job.experiment_id
        fast_demo = bool(job.fast_demo)
        seed = job.seed
        db.commit()
    finally:
        db.close()

    try:
        _runner_fn(exp_id, fast_demo, seed)
        db2 = SessionLocal()
        try:
            job2 = db2.query(TrainingJob).filter(TrainingJob.id == job_id).first()
            exp2 = db2.query(Experiment).filter(Experiment.id == exp_id).first()
            if job2:
                if exp2 and exp2.status == "failed":
                    job2.status = "failed"
                    job2.error_message = exp2.error_message or "Training failed."
                else:
                    job2.status = "done"
                job2.finished_at = _utcnow()
                db2.commit()
        finally:
            db2.close()
    except Exception as exc:
        logger.exception("Background training job %s (exp %s) failed", job_id, exp_id)
        db3 = SessionLocal()
        try:
            job3 = db3.query(TrainingJob).filter(TrainingJob.id == job_id).first()
            exp3 = db3.query(Experiment).filter(Experiment.id == exp_id).first()
            if job3:
                job3.status = "failed"
                job3.error_message = str(exc)[:500]
                job3.finished_at = _utcnow()
            if exp3 and exp3.status != "completed":
                exp3.status = "failed"
                exp3.error_message = str(exc)[:500]
            db3.commit()
        finally:
            db3.close()
    return True


def _worker_loop() -> None:
    while not _stop_event.is_set():
        try:
            worked = _process_one_job()
        except Exception as exc:
            logger.exception("Job queue worker error: %s", exc)
            worked = False
        if not worked:
            _wake_event.wait(timeout=1.5)
            _wake_event.clear()


def start_worker() -> None:
    global _worker_thread
    with _lock:
        if _worker_thread is not None and _worker_thread.is_alive():
            return
        _stop_event.clear()
        recover_interrupted_jobs()
        _worker_thread = threading.Thread(
            target=_worker_loop,
            name="automl-training-worker",
            daemon=True,
        )
        _worker_thread.start()
        _wake_event.set()
        logger.info("Training job queue worker started.")


def wake_worker() -> None:
    """Ensure the worker thread is alive (when a runner is registered) and wake it."""
    if _runner_fn is not None and (_worker_thread is None or not _worker_thread.is_alive()):
        start_worker()
    _wake_event.set()


def get_queue_info(db, experiment_id: int) -> dict:
    """Return real queue position for the latest job of an experiment."""
    job = (
        db.query(TrainingJob)
        .filter(TrainingJob.experiment_id == experiment_id)
        .order_by(TrainingJob.id.desc())
        .first()
    )
    if not job:
        return {"job_id": None, "job_status": None, "queue_position": 0, "jobs_ahead": 0, "error_message": None}

    jobs_ahead = 0
    queue_position = 0
    if job.status == "queued":
        running_ahead = db.query(TrainingJob).filter(TrainingJob.status == "running").count()
        queued_ahead = (
            db.query(TrainingJob)
            .filter(TrainingJob.status == "queued", TrainingJob.id < job.id)
            .count()
        )
        jobs_ahead = running_ahead + queued_ahead
        queue_position = jobs_ahead + 1

    return {
        "job_id": job.id,
        "job_status": job.status,
        "queue_position": queue_position,
        "jobs_ahead": jobs_ahead,
        "error_message": job.error_message,
    }


def stop_worker() -> None:
    _stop_event.set()
    _wake_event.set()
    if _worker_thread is not None and _worker_thread.is_alive():
        _worker_thread.join(timeout=2.0)


def job_to_dict(job: Optional[TrainingJob]) -> Optional[dict]:
    if not job:
        return None
    return {
        "id": job.id,
        "experiment_id": job.experiment_id,
        "status": job.status,
        "fast_demo": bool(job.fast_demo),
        "seed": job.seed,
        "attempts": job.attempts,
        "error_message": job.error_message,
        "created_at": str(job.created_at) if job.created_at else None,
        "started_at": str(job.started_at) if job.started_at else None,
        "finished_at": str(job.finished_at) if job.finished_at else None,
    }
