import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

import torch
from torch import nn

from app.core.config import Settings
from app.ml import model_10k as legacy
from app.ml import model_10_shared as newer
from app.ml.model_v4 import V4Predictor

log = logging.getLogger(__name__)
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
_T = TypeVar("_T")


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size >= 1024:
        return False
    return path.read_bytes().startswith(_LFS_HEADER)


def _try_load(path: Path, loader: Callable[[], _T]) -> _T | None:
    if not path.is_file():
        log.warning("Checkpoint not found at %s; skipping.", path)
        return None
    if _is_lfs_pointer(path):
        log.warning("Skipping unpulled Git LFS pointer at %s (run 'git lfs pull' to enable).", path)
        return None
    return loader()


@dataclass(frozen=True)
class Models:
    device: torch.device
    legacy: nn.Module | None
    newer: tuple[nn.Module | None, nn.Module | None]
    new_order: list[int]
    v4: V4Predictor | None = None

    @property
    def ensemble_ready(self) -> bool:
        return self.v4 is not None and self.legacy is not None and all(m is not None for m in self.newer)

    @property
    def loaded_count(self) -> int:
        return int(self.legacy is not None) + sum(m is not None for m in self.newer) + int(self.v4 is not None)


def load_models(settings: Settings) -> Models:
    """Load available checkpoints once and align output indices for the 10-class ensemble."""
    if len(newer.CLASS_NAMES) != len(legacy.CLASSES) or set(newer.CLASS_NAMES) != set(legacy.CLASSES):
        raise ValueError("The supplied model class lists are incompatible.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a, b, c = settings.checkpoints
    model_a = _try_load(a, lambda: legacy.load_model(str(a), device))
    model_b = _try_load(b, lambda: newer.AbhisModel.load_from_checkpoint(b, device))
    model_c = _try_load(c, lambda: newer.AbhisModel.load_from_checkpoint(c, device))

    v4_model = None
    det_path = settings.yolo_detector_checkpoint
    cls_path = settings.v4_classifier_checkpoint
    if det_path.is_file() and cls_path.is_file() and not _is_lfs_pointer(det_path) and not _is_lfs_pointer(cls_path):
        v4_model = V4Predictor.load(
            detector_path=det_path,
            classifier_path=cls_path,
            device=device,
            yolo_conf=settings.v4_yolo_conf,
            crop_padding=settings.v4_crop_padding,
        )
    else:
        log.warning("v4 weights not loaded (detector=%s, classifier=%s).", det_path, cls_path)

    return Models(
        device=device,
        legacy=model_a,
        newer=(model_b, model_c),
        new_order=[newer.CLASS_NAMES.index(label) for label in legacy.CLASSES],
        v4=v4_model,
    )
