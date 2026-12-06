from fastapi import APIRouter, Request

from app.ml.model_10k import CLASSES
from app.ml.model_v4 import CLASSES as V4_CLASSES, FRAME_COUNT as V4_FRAME_COUNT

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict:
    service = request.app.state.service
    s = service.settings
    models = service.models
    v4_ready = models.v4 is not None
    return {
        "status": "ok",
        "model_loaded": models.ensemble_ready or v4_ready,
        "models_loaded": models.loaded_count,
        "classes": CLASSES,
        "v4_classes": models.v4.classes if v4_ready else V4_CLASSES,
        "device": str(models.device),
        "frames": [s.legacy_frames, s.new_frames, s.new_frames],
        "v4_frames": models.v4.seq_len if v4_ready else V4_FRAME_COUNT,
        "available_models": [
            {"id": "ensemble", "label": "Ensemble (Models 1–3)", "ready": models.ensemble_ready},
            {"id": "v4", "label": "v4 (Cropped Striker+Bat Model)", "ready": v4_ready},
        ],
        "gemini_configured": bool(s.gemini_key.get_secret_value()),
        "max_upload_mb": s.max_upload_mb,
        "allowed_file_types": s.extensions,
    }
