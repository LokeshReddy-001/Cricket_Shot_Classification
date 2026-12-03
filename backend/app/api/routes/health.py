from fastapi import APIRouter, Request

from app.ml.model_10k import CLASSES

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict:
    service = request.app.state.service
    s = service.settings
    return {"status": "ok", "model_loaded": True, "models_loaded": 3, "classes": CLASSES,
            "device": str(service.models.device), "frames": [s.legacy_frames, s.new_frames, s.new_frames],
            "gemini_configured": bool(s.gemini_key.get_secret_value()), "max_upload_mb": s.max_upload_mb,
            "allowed_file_types": s.extensions}
