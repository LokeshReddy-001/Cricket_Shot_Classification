from dataclasses import dataclass

import torch
from torch import nn

from app.core.config import Settings
from app.ml import model_10k as legacy
from app.ml import model_10_shared as newer


@dataclass(frozen=True)
class Models:
    device: torch.device
    legacy: nn.Module
    newer: tuple[nn.Module, nn.Module]
    new_order: list[int]


def load_models(settings: Settings) -> Models:
    """Load three checkpoints once and align output indices to the beta labels."""
    if len(newer.CLASS_NAMES) != len(legacy.CLASSES) or set(newer.CLASS_NAMES) != set(legacy.CLASSES):
        raise ValueError("The supplied model class lists are incompatible.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a, b, c = settings.checkpoints
    return Models(device, legacy.load_model(str(a), device),
                  (newer.AbhisModel.load_from_checkpoint(b, device), newer.AbhisModel.load_from_checkpoint(c, device)),
                  [newer.CLASS_NAMES.index(label) for label in legacy.CLASSES])
