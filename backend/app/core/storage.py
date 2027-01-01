"""Safe disk storage helpers and per-user artifact cleanup."""
import logging
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def delete_file_safe(file_path: Optional[str]) -> bool:
    """Delete a file only if it exists inside the configured storage root."""
    if not file_path:
        return False
    try:
        p = Path(file_path)
        if not p.is_absolute():
            p = settings.storage_path / p
        if not _is_within_root(p, settings.storage_path):
            logger.warning("Refused to delete path outside storage root: %s", p)
            return False
        if p.exists() and p.is_file():
            p.unlink(missing_ok=True)
            return True
    except Exception as exc:
        logger.warning("Could not delete file %s: %s", file_path, exc)
    return False


def delete_experiment_artifacts(exp_id: int, report_path: Optional[str] = None) -> None:
    """Remove persisted model, preprocessor, metadata, and report files for an experiment."""
    candidates = [
        settings.models_path / f"model_{exp_id}.joblib",
        settings.models_path / f"model_{exp_id}_preprocessor.joblib",
        settings.models_path / f"model_{exp_id}_metadata.json",
        settings.reports_path / f"report_{exp_id}.html",
    ]
    if report_path:
        candidates.append(Path(report_path))
    for path in candidates:
        delete_file_safe(str(path))


def get_user_storage_bytes(db, user_id: int) -> int:
    """Total bytes currently used by a user's datasets, model artifacts, and reports."""
    from sqlalchemy import func
    from app.core.database import Dataset, ModelArtifact, Report

    ds_bytes = (
        db.query(func.coalesce(func.sum(Dataset.file_size), 0))
        .filter(Dataset.owner_id == user_id)
        .scalar()
        or 0
    )
    model_bytes = (
        db.query(func.coalesce(func.sum(ModelArtifact.file_size), 0))
        .filter(ModelArtifact.owner_id == user_id)
        .scalar()
        or 0
    )
    report_bytes = (
        db.query(func.coalesce(func.sum(Report.file_size), 0))
        .filter(Report.owner_id == user_id)
        .scalar()
        or 0
    )
    return int(ds_bytes) + int(model_bytes) + int(report_bytes)


def delete_user_files(db, user_id: int) -> int:
    """Delete every stored file owned by a user before deleting their account."""
    from app.core.database import Dataset, Experiment, ModelArtifact, Prediction, Report

    removed = 0
    for ds in db.query(Dataset).filter(Dataset.owner_id == user_id).all():
        if delete_file_safe(ds.file_path):
            removed += 1
    for exp in db.query(Experiment).filter(Experiment.owner_id == user_id).all():
        delete_experiment_artifacts(exp.id, exp.report_path)
    for model in db.query(ModelArtifact).filter(ModelArtifact.owner_id == user_id).all():
        for p in (model.model_path, model.preprocessor_path, model.metadata_path):
            if delete_file_safe(p):
                removed += 1
    for report in db.query(Report).filter(Report.owner_id == user_id).all():
        if delete_file_safe(report.file_path):
            removed += 1
    for pred in db.query(Prediction).filter(Prediction.owner_id == user_id).all():
        if delete_file_safe(pred.batch_file_path):
            removed += 1
        try:
            import json
            res = json.loads(pred.result_json) if pred.result_json else {}
            pred_file = res.get("predictions_file")
            if pred_file:
                if delete_file_safe(pred_file):
                    removed += 1
                if delete_file_safe(str(settings.predictions_path / Path(pred_file).name)):
                    removed += 1
        except Exception:
            pass
    return removed
