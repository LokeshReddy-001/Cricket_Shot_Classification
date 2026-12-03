from pathlib import Path

import torch

from app.core.config import Settings
from app.ml.model_10k import CLASSES, sample_video
from app.ml.model_loader import Models
from app.ml.model_10_shared import preprocess_video
from app.schemas.jobs import Prediction


@torch.inference_mode()
def predict(clip: Path, models: Models, settings: Settings) -> list[Prediction]:
    """Average aligned probability vectors, sharing only the two newer models' inputs."""
    legacy_input = sample_video(str(clip), settings.legacy_frames).to(models.device)
    probabilities = [models.legacy(legacy_input).softmax(dim=-1)[0]]
    new_input, _ = preprocess_video(clip, n_frames=settings.new_frames)
    new_input = new_input.to(models.device)
    for model in models.newer:
        probabilities.append(model(new_input).softmax(dim=-1)[0, models.new_order])
    combined = sum(p * w for p, w in zip(probabilities, settings.weights)) / sum(settings.weights)
    values, indices = combined.topk(3)
    return [Prediction(label=CLASSES[i], confidence=round(v * 100, 2)) for i, v in zip(indices.tolist(), values.tolist())]
