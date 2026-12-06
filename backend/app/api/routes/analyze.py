from pathlib import Path
from uuid import UUID, uuid4

import torch
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.core.config import Settings
from app.ml.model_10k import CLASSES, sample_video
from app.schemas.jobs import Accepted, Job, ModelChoice

router = APIRouter()


def persist_upload(video: UploadFile, job_id: UUID, settings: Settings) -> Path:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in settings.extensions:
        raise HTTPException(415, "Choose a supported video: " + ", ".join(settings.extensions))
    path = settings.storage / "uploads" / f"{job_id}{suffix}"
    limit = settings.max_upload_mb * 1024**2
    if video.size is not None and video.size > limit:
        raise HTTPException(413, f"This video exceeds the {settings.max_upload_mb} MB limit.")
    try:
        with path.open("xb") as dest:
            size = 0
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"This video exceeds the {settings.max_upload_mb} MB limit.")
                dest.write(chunk)
            if not size:
                raise HTTPException(400, "That file is empty. Choose another video.")
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise


@router.post("/analyze", status_code=202, response_model=Accepted)
def analyze(
    request: Request,
    video: UploadFile = File(...),
    model: ModelChoice = Form("ensemble"),
) -> Accepted:
    service = request.app.state.service
    if model == "v4" and service.models.v4 is None:
        raise HTTPException(503, "v4 model weights are not loaded.")
    if model == "ensemble" and not service.models.ensemble_ready:
        raise HTTPException(503, "Ensemble checkpoints are not loaded (run 'git lfs pull' to download them).")
    job = Job(job_id=uuid4(), model=model)
    path = persist_upload(video, job.job_id, service.settings)
    try:
        service.submit(job, path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return Accepted(job_id=job.job_id)


@router.post("/predict")
def beta_predict(request: Request, video: UploadFile = File(...)) -> dict:
    """Preserve the original single-shot endpoint and its fractional confidence scale."""
    service = request.app.state.service
    if service.models.legacy is None:
        raise HTTPException(503, "Legacy checkpoint is not loaded (run 'git lfs pull' to download it).")
    path = persist_upload(video, uuid4(), service.settings)

    @torch.inference_mode()
    def classify() -> dict:
        frames = sample_video(str(path)).to(service.models.device)
        scores, indices = service.models.legacy(frames).softmax(-1)[0].topk(3)
        picks = [{"label": CLASSES[i], "confidence": round(v, 4)} for i, v in zip(indices.tolist(), scores.tolist())]
        return {"prediction": picks[0]["label"], "confidence": picks[0]["confidence"],
                "top_predictions": picks, "frames_analyzed": 20}

    try:
        return service.pool.submit(classify).result()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)
