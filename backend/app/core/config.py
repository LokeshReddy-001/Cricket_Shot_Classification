import math
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

BACKEND = Path(__file__).resolve().parents[2]
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/mov", ".avi": "video/avi",
               ".mkv": "video/x-matroska", ".webm": "video/webm"}


def executable(name: str) -> str:
    override = os.getenv(name.upper() + "_BIN")
    if override:
        return str(BACKEND / override)
    installed = shutil.which(name)
    portable = BACKEND / ".tools" / "node_modules" / f"@{name}-installer" / "win32-x64" / f"{name}.exe"
    return installed or (str(portable) if portable.is_file() else name)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    gemini_key: SecretStr
    gemini_model: str
    checkpoints: tuple[Path, Path, Path]
    weights: tuple[float, float, float]
    legacy_frames: int = Field(gt=0)
    new_frames: int = Field(gt=0)
    padding: float = Field(ge=0)
    max_upload_mb: int = Field(gt=0)
    extensions: list[str]
    cors_origins: list[str]
    storage: Path
    ffmpeg: str
    ffprobe: str

    @model_validator(mode="after")
    def check_settings(self):
        if min(self.weights) < 0 or not 0 < sum(self.weights) < math.inf:
            raise ValueError("Set three nonnegative ensemble weights with a positive finite sum.")
        if not self.extensions or set(self.extensions) - VIDEO_TYPES.keys():
            raise ValueError("ALLOWED_FILE_TYPES must contain supported video extensions.")
        return self

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(BACKEND / ".env")
        def items(name: str, default: str) -> list[str]:
            return [value.strip() for value in os.getenv(name, default).split(",") if value.strip()]

        paths = [
            os.getenv("LEGACY_CHECKPOINT", "app/ml/Models/Model 10k.ckpt"),
            os.getenv("MODEL_B_CHECKPOINT", "app/ml/Models/Model 10 - 1.ckpt"),
            os.getenv("MODEL_C_CHECKPOINT", "app/ml/Models/Model 10 - 2.ckpt"),
        ]
        return cls(
            gemini_key=os.getenv("GEMINI_API_KEY", ""), gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            checkpoints=tuple((BACKEND / path).resolve() for path in paths),
            weights=items("ENSEMBLE_WEIGHTS", "1,1,1"),
            legacy_frames=os.getenv("LEGACY_FRAMES", "20"), new_frames=os.getenv("NEW_FRAMES", "30"),
            padding=os.getenv("SHOT_PADDING_SECONDS", "0.5"), max_upload_mb=os.getenv("MAX_UPLOAD_MB", "250"),
            extensions=[ext.lower() for ext in items("ALLOWED_FILE_TYPES", ",".join(VIDEO_TYPES))],
            cors_origins=items("CORS_ORIGINS", "http://localhost:5174,http://127.0.0.1:5174"),
            storage=(BACKEND / os.getenv("STORAGE_DIR", "storage")).resolve(),
            ffmpeg=executable("ffmpeg"), ffprobe=executable("ffprobe"),
        )
