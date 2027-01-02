"""Dataset upload, listing, profiling, and deletion routes (per-user private)."""
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.auth import check_storage_quota, effective_limits, get_or_create_usage, require_user
from app.core.config import settings
from app.core.database import Dataset, Experiment, User, get_db
from app.core.security import generate_safe_filename, validate_file_extension
from app.core.storage import delete_file_safe
from app.services.profiler import DatasetProfiler
from app.services.sample_datasets import build_sample_dataframe, list_sample_catalog
from app.services.suitability import assess_suitability
from app.utils.file_utils import load_dataframe

logger = logging.getLogger(__name__)
router = APIRouter()


def _unusable_structure(df: pd.DataFrame) -> Optional[str]:
    rows, cols = df.shape
    if cols == 0:
        return "The file parsed successfully but contains no columns."
    if rows == 0:
        return (
            "The file has a header row but no data rows. Add at least "
            "a few rows of data and upload it again."
        )
    if cols < 2:
        return (
            f"The file has only {cols} column. AutoML needs at least one "
            "feature column plus a target column."
        )
    if bool(df.isnull().to_numpy().all()):
        return "Every cell in the file is empty."
    return None


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Upload a CSV or XLSX dataset owned by the signed-in user."""
    if not file.filename:
        raise HTTPException(400, "No file provided.")
    if not validate_file_extension(file.filename):
        raise HTTPException(400, "Only .csv and .xlsx files are supported.")

    limits = effective_limits(user)
    max_file_mb = limits["max_file_size_mb"]
    max_file_bytes = max_file_mb * 1024 * 1024
    limit_label = f"{max_file_mb // 1024} GB" if max_file_mb >= 1024 else f"{max_file_mb} MB"
    size_error_msg = f"Dataset exceeds the maximum allowed size of {limit_label}."

    if file.size and file.size > max_file_bytes:
        raise HTTPException(400, size_error_msg)

    safe_name = generate_safe_filename(file.filename)
    file_path = settings.datasets_path / safe_name
    chunk_size = 1024 * 1024
    total_size = 0

    try:
        with open(file_path, "wb") as f:
            while chunk := await file.read(chunk_size):
                total_size += len(chunk)
                if total_size > max_file_bytes:
                    raise HTTPException(400, size_error_msg)
                f.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise
    except Exception:
        file_path.unlink(missing_ok=True)
        raise HTTPException(400, "Failed to upload file.")

    if total_size == 0:
        file_path.unlink(missing_ok=True)
        raise HTTPException(400, "The uploaded file is empty (0 bytes).")

    # Enforce per-user total storage quota
    try:
        check_storage_quota(db, user, total_size)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    try:
        df = load_dataframe(file_path)
    except Exception as e:
        logger.warning("Dataset parse failed for user %s: %s", user.id, type(e).__name__)
        file_path.unlink(missing_ok=True)
        raise HTTPException(400, "Could not read this file as a valid CSV or Excel spreadsheet.")

    problem = _unusable_structure(df)
    if problem:
        file_path.unlink(missing_ok=True)
        raise HTTPException(400, problem)

    dataset = Dataset(
        owner_id=user.id,
        filename=safe_name,
        original_filename=Path(file.filename).name[:255],
        file_path=str(file_path),
        file_size=total_size,
        rows=len(df),
        columns=len(df.columns),
    )
    db.add(dataset)
    usage = get_or_create_usage(db, user.id)
    usage.upload_bytes += total_size
    db.commit()
    db.refresh(dataset)

    return {
        "id": dataset.id,
        "filename": safe_name,
        "original_filename": dataset.original_filename,
        "rows": len(df),
        "columns": len(df.columns),
        "file_size": total_size,
        "uploaded_at": str(dataset.uploaded_at),
        "column_names": list(df.columns),
    }


@router.get("")
async def list_datasets(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """List only the signed-in user's datasets."""
    datasets = (
        db.query(Dataset)
        .filter(Dataset.owner_id == user.id)
        .order_by(Dataset.id.desc())
        .all()
    )
    return [
        {
            "id": ds.id,
            "filename": ds.filename,
            "original_filename": ds.original_filename,
            "rows": ds.rows,
            "columns": ds.columns,
            "file_size": ds.file_size,
            "uploaded_at": str(ds.uploaded_at),
            "has_profile": ds.profile_json is not None,
        }
        for ds in datasets
    ]


@router.get("/samples")
async def get_sample_datasets():
    """Return metadata for built-in scikit-learn sample datasets."""
    return {"samples": list_sample_catalog()}


@router.post("/samples/{sample_key}/use")
async def use_sample_dataset(
    sample_key: str,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Add a private, idempotent copy of a built-in sample dataset to the user's account."""
    try:
        meta, df = build_sample_dataframe(sample_key)
    except KeyError:
        raise HTTPException(404, "Sample dataset not found.")

    existing = (
        db.query(Dataset)
        .filter(Dataset.owner_id == user.id, Dataset.original_filename == meta["filename"])
        .first()
    )
    if existing:
        return {
            "id": existing.id,
            "already_existed": True,
            "suggested_target": meta["target_column"],
            "suggested_problem_type": meta["problem_type"],
            "dataset": {
                "id": existing.id,
                "filename": existing.filename,
                "original_filename": existing.original_filename,
                "rows": existing.rows,
                "columns": existing.columns,
                "file_size": existing.file_size,
                "uploaded_at": str(existing.uploaded_at),
                "has_profile": existing.profile_json is not None,
            },
        }

    safe_name = generate_safe_filename(meta["filename"])
    file_path = settings.datasets_path / safe_name
    df.to_csv(file_path, index=False)
    total_size = int(file_path.stat().st_size)

    try:
        check_storage_quota(db, user, total_size)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    profiler = DatasetProfiler()
    profile = profiler.profile(df)
    profile["suggested_target"] = meta["target_column"]
    profile["suggested_problem_type"] = meta["problem_type"]
    _with_column_names(profile)

    ds = Dataset(
        owner_id=user.id,
        filename=safe_name,
        original_filename=meta["filename"],
        file_path=str(file_path),
        file_size=total_size,
        rows=len(df),
        columns=len(df.columns),
        profile_json=json.dumps(profile, default=str),
    )
    db.add(ds)
    usage = get_or_create_usage(db, user.id)
    usage.upload_bytes += total_size
    db.commit()
    db.refresh(ds)

    return {
        "id": ds.id,
        "already_existed": False,
        "suggested_target": meta["target_column"],
        "suggested_problem_type": meta["problem_type"],
        "dataset": {
            "id": ds.id,
            "filename": ds.filename,
            "original_filename": ds.original_filename,
            "rows": ds.rows,
            "columns": ds.columns,
            "file_size": ds.file_size,
            "uploaded_at": str(ds.uploaded_at),
            "has_profile": True,
        },
    }


@router.get("/{dataset_id}")
async def get_dataset(
    dataset_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Dataset not found.")
    return {
        "id": ds.id,
        "filename": ds.filename,
        "original_filename": ds.original_filename,
        "rows": ds.rows,
        "columns": ds.columns,
        "file_size": ds.file_size,
        "uploaded_at": str(ds.uploaded_at),
        "has_profile": ds.profile_json is not None,
    }


@router.delete("/{dataset_id}")
async def delete_dataset(
    dataset_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Dataset not found.")

    exps = db.query(Experiment).filter(Experiment.dataset_id == dataset_id, Experiment.owner_id == user.id).count()
    if exps > 0:
        raise HTTPException(
            400,
            f"Cannot delete dataset: referenced by {exps} experiment(s). Delete those experiments first.",
        )

    delete_file_safe(ds.file_path)
    db.delete(ds)
    db.commit()
    return {"message": f"Dataset {dataset_id} deleted successfully", "id": dataset_id}


def _with_column_names(profile: dict) -> dict:
    if not profile.get("column_names"):
        profile["column_names"] = [
            cp.get("name")
            for cp in profile.get("column_profiles", [])
            if cp.get("name")
        ]
    return profile


@router.get("/{dataset_id}/profile")
async def profile_dataset(
    dataset_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Dataset not found.")

    if ds.profile_json:
        return _with_column_names(json.loads(ds.profile_json))

    try:
        df = load_dataframe(ds.file_path)
    except Exception:
        raise HTTPException(500, "Failed to read dataset file.")

    profiler = DatasetProfiler()
    profile = profiler.profile(df)
    target, ptype = profiler.suggest_target(profile)
    profile["dataset_id"] = dataset_id
    profile["suggested_target"] = target
    profile["suggested_problem_type"] = ptype
    _with_column_names(profile)

    ds.profile_json = json.dumps(profile, default=str)
    db.commit()
    return profile


@router.get("/{dataset_id}/suitability")
async def dataset_suitability(
    dataset_id: int,
    target_column: str = None,
    problem_type: str = None,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Dataset not found.")

    try:
        df = load_dataframe(ds.file_path)
    except Exception:
        raise HTTPException(500, "Failed to read dataset file.")

    if ds.profile_json:
        profile = json.loads(ds.profile_json)
    else:
        profiler = DatasetProfiler()
        profile = profiler.profile(df)
        target, ptype = profiler.suggest_target(profile)
        profile["dataset_id"] = dataset_id
        profile["suggested_target"] = target
        profile["suggested_problem_type"] = ptype
        ds.profile_json = json.dumps(profile, default=str)
        db.commit()

    suggested_target = profile.get("suggested_target")
    suggested_type = profile.get("suggested_problem_type")
    chosen = target_column or suggested_target
    chosen_type = problem_type if problem_type in ("classification", "regression") else None

    result = assess_suitability(df, profile["column_profiles"], chosen, chosen_type)

    return {
        "dataset_id": dataset_id,
        "original_filename": ds.original_filename,
        "filename": ds.filename,
        "suggested_target": suggested_target,
        "suggested_problem_type": suggested_type,
        "target_column": chosen,
        "problem_type_requested": problem_type,
        "warnings_from_profile": profile.get("warnings", []),
        "column_type_summary": profile.get("column_type_summary", {}),
        "duplicate_rows": profile.get("duplicate_rows"),
        "duplicate_percentage": profile.get("duplicate_percentage"),
        **result,
    }


@router.get("/{dataset_id}/columns")
async def get_columns(
    dataset_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.owner_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Dataset not found.")
    try:
        df = load_dataframe(ds.file_path, nrows=0)
        return {"columns": list(df.columns)}
    except Exception:
        return {"columns": []}
