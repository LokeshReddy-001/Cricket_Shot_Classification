from pathlib import Path

import torch

from app.core.config import Settings
from app.ml.model_10k import CLASSES, sample_video
from app.ml.model_loader import Models
from app.ml.model_10_shared import preprocess_video
from app.schemas.jobs import Prediction


# None means the source label gives no preference among the ten targets.
V4_TARGETS = {
    "Cover Drive": "cover", "Defensive": "defense", "Down The Wicket": None,
    "Flick": "flick", "Hook": "hook", "Late Cut": "late_cut",
    "Lofted Legside": "lofted", "Lofted Offside": "lofted", "Pull": "pull",
    "Reverse Sweep": "sweep", "Scoop": None, "Square Cut": "square_cut",
    "Straight Drive": "straight", "Sweep": "sweep", "Upper Cut": None,
}


def project_v4(scores: dict[str, float]) -> dict[str, float]:
    """Pool related shots and distribute unmatched mass uniformly."""
    if scores.keys() != V4_TARGETS.keys():
        raise ValueError("Unexpected v4 classifier labels.")
    neutral = sum(scores[k] for k, target in V4_TARGETS.items() if target is None)
    result = dict.fromkeys(CLASSES, neutral / len(CLASSES))
    for label, target in V4_TARGETS.items():
        if target is not None:
            result[target] += scores[label]
    return result


@torch.inference_mode()
def predict(clip: Path, models: Models, settings: Settings) -> list[Prediction]:
    """Average aligned probability vectors, sharing only the two newer models' inputs."""
    legacy_input = sample_video(str(clip), settings.legacy_frames).to(models.device)
    probabilities = [models.legacy(legacy_input).softmax(dim=-1)[0]]
    new_input, _ = preprocess_video(clip, n_frames=settings.new_frames)
    new_input = new_input.to(models.device)
    for model in models.newer:
        probabilities.append(model(new_input).softmax(dim=-1)[0, models.new_order])
    mapped = project_v4(models.v4.predict_video(clip)["probabilities"])
    probabilities.append(probabilities[0].new_tensor([mapped[label] for label in CLASSES]))
    combined = sum(p * w for p, w in zip(probabilities, settings.weights, strict=True)) / sum(settings.weights)
    values, indices = combined.topk(3)
    return [Prediction(label=CLASSES[i], confidence=round(v * 100, 2)) for i, v in zip(indices.tolist(), values.tolist())]
