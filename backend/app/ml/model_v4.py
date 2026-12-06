"""Isolated v4 inference pipeline: YOLO striker+bat cropper + EfficientNet/BiGRU classifier."""

from __future__ import annotations

import math
import pathlib
import time
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torchvision.models import efficientnet_b0
from ultralytics import YOLO

from app.ml.model_10_shared import IMAGENET_MEAN, IMAGENET_STD, extract_frames_uniform
from app.schemas.jobs import Prediction

CLASSES: list[str] = [
    "Cover Drive",
    "Defensive",
    "Down The Wicket",
    "Flick",
    "Hook",
    "Late Cut",
    "Lofted Legside",
    "Lofted Offside",
    "Pull",
    "Reverse Sweep",
    "Scoop",
    "Square Cut",
    "Straight Drive",
    "Sweep",
    "Upper Cut",
]

FRAME_COUNT = 20
IMAGE_SIZE = 160


class V4SpatialAttention(nn.Module):
    """Channel-wise squeeze-and-excitation attention over pooled 1280-d frame features."""

    def __init__(self, feature_dim: int = 1280):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 8),
            nn.ReLU(),
            nn.Linear(feature_dim // 8, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class V4TemporalAttention(nn.Module):
    """Temporal self-attention pooling across sequence timesteps."""

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, 1),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.attn(x)
        return (x * weights).sum(dim=1), weights


class V4ShotClassifier(nn.Module):
    """Reconstructed PyTorch architecture matching v4_classifier_weights.pt."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        temporal_dim: int = 256,
        seq_len: int = FRAME_COUNT,
        img_size: int = IMAGE_SIZE,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.temporal_dim = temporal_dim
        self.seq_len = seq_len
        self.img_size = img_size
        self.feature_dim = 1280

        self.backbone = efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity()
        self.spatial_attn = V4SpatialAttention(self.feature_dim)
        self.bi_gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=temporal_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        self.temporal_attn = V4TemporalAttention(temporal_dim * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(temporal_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, frames, channels, height, width = x.shape
        features = self.backbone(x.reshape(batch * frames, channels, height, width))
        features = self.spatial_attn(features).reshape(batch, frames, self.feature_dim)
        encoded, _ = self.bi_gru(features)
        attended, attn_weights = self.temporal_attn(encoded)
        logits = self.classifier(attended)
        if return_attention:
            return logits, attn_weights
        return logits

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Union[str, pathlib.Path],
        device: Optional[torch.device] = None,
    ) -> tuple["V4ShotClassifier", list[str]]:
        path = pathlib.Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"v4 classifier checkpoint not found: {path.resolve()}")
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            state_dict = payload["model_state_dict"]
            classes = list(payload.get("classes") or CLASSES)
            num_classes = int(payload.get("num_classes", len(classes)))
            seq_len = int(payload.get("seq_len", FRAME_COUNT))
            img_size = int(payload.get("img_size", IMAGE_SIZE))
        elif isinstance(payload, dict):
            state_dict = payload.get("state_dict", payload)
            classes = list(CLASSES)
            num_classes = len(classes)
            seq_len = FRAME_COUNT
            img_size = IMAGE_SIZE
        else:
            raise ValueError(f"Unexpected v4 checkpoint payload type: {type(payload)}")

        model = cls(num_classes=num_classes, seq_len=seq_len, img_size=img_size)
        model.load_state_dict(state_dict, strict=True)
        return model.to(device).eval(), classes


def select_best_box(result) -> Optional[tuple[float, float, float, float]]:
    """Return the highest-confidence xyxy box from a YOLO prediction result, or None."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None
    best_idx = int(boxes.conf.argmax().item())
    coords = boxes.xyxy[best_idx].tolist()
    return float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])


def expand_and_clamp_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    """Expand an xyxy bounding box proportionally by `padding` and clamp to frame bounds."""
    x1, y1, x2, y2 = box
    pad_x = max(0.0, x2 - x1) * padding
    pad_y = max(0.0, y2 - y1) * padding
    nx1 = max(0, int(math.floor(x1 - pad_x)))
    ny1 = max(0, int(math.floor(y1 - pad_y)))
    nx2 = min(width, int(math.ceil(x2 + pad_x)))
    ny2 = min(height, int(math.ceil(y2 + pad_y)))
    if nx2 <= nx1 or ny2 <= ny1:
        return 0, 0, width, height
    return nx1, ny1, nx2, ny2


class V4Predictor:
    """Two-stage v4 pipeline: YOLO striker+bat cropper followed by V4ShotClassifier."""

    def __init__(
        self,
        detector: YOLO,
        classifier: V4ShotClassifier,
        classes: list[str],
        device: torch.device,
        yolo_conf: float = 0.25,
        crop_padding: float = 0.15,
    ):
        self.detector = detector
        self.classifier = classifier
        self.classes = classes
        self.device = device
        self.seq_len = classifier.seq_len
        self.img_size = classifier.img_size
        self.yolo_conf = yolo_conf
        self.crop_padding = crop_padding
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    @classmethod
    def load(
        cls,
        detector_path: Union[str, pathlib.Path],
        classifier_path: Union[str, pathlib.Path],
        device: Optional[torch.device] = None,
        yolo_conf: float = 0.25,
        crop_padding: float = 0.15,
    ) -> "V4Predictor":
        detector_file = pathlib.Path(detector_path)
        if not detector_file.is_file():
            raise FileNotFoundError(f"YOLO detector weights not found: {detector_file.resolve()}")
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        detector = YOLO(str(detector_file))
        classifier, classes = V4ShotClassifier.load_from_checkpoint(classifier_path, device=device)
        return cls(
            detector=detector,
            classifier=classifier,
            classes=classes,
            device=device,
            yolo_conf=yolo_conf,
            crop_padding=crop_padding,
        )

    def _yolo_device(self) -> str:
        return str(self.device) if self.device.type == "cuda" else "cpu"

    def preprocess_video(self, video_path: Union[str, pathlib.Path]) -> torch.Tensor:
        """Sample frames, crop striker+bat boxes with fallback, and normalize to [1, T, 3, H, W]."""
        raw_frames = extract_frames_uniform(video_path, n_frames=self.seq_len)
        pil_frames = [Image.fromarray(frame) for frame in raw_frames]
        results = self.detector.predict(
            pil_frames,
            conf=self.yolo_conf,
            verbose=False,
            device=self._yolo_device(),
        )

        last_box: Optional[tuple[int, int, int, int]] = None
        tensors: list[torch.Tensor] = []
        for pil_frame, result in zip(pil_frames, results):
            width, height = pil_frame.size
            detected = select_best_box(result)
            if detected is not None:
                crop_box = expand_and_clamp_box(detected, width, height, self.crop_padding)
                last_box = crop_box
            elif last_box is not None:
                lx1, ly1, lx2, ly2 = last_box
                crop_box = (max(0, lx1), max(0, ly1), min(width, lx2), min(height, ly2))
                if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                    crop_box = (0, 0, width, height)
            else:
                crop_box = (0, 0, width, height)

            cropped = pil_frame.crop(crop_box)
            tensors.append(self.transform(cropped))

        return torch.stack(tensors).unsqueeze(0)

    @torch.inference_mode()
    def predict_video(self, video_path: Union[str, pathlib.Path]) -> dict:
        """Run full v4 inference and return the same dictionary structure as model_10_shared."""
        start_time = time.perf_counter()
        video_tensor = self.preprocess_video(video_path).to(self.device)
        logits, attn_weights = self.classifier(video_tensor, return_attention=True)
        probabilities = F.softmax(logits, dim=-1)[0]
        inference_time = time.perf_counter() - start_time

        top_prob, top_idx = torch.max(probabilities, dim=-1)
        predicted_class = self.classes[int(top_idx.item())]
        probs_dict = {name: float(probabilities[idx].item()) for idx, name in enumerate(self.classes)}
        sorted_probs = dict(sorted(probs_dict.items(), key=lambda item: item[1], reverse=True))

        return {
            "video_path": str(video_path),
            "predicted_shot": predicted_class,
            "predicted_class": predicted_class,
            "confidence": float(top_prob.item()),
            "probabilities": sorted_probs,
            "inference_time": inference_time,
            "attention_weights": attn_weights[0, :, 0].cpu().numpy(),
            "device": str(self.device),
        }

    @torch.inference_mode()
    def predict(self, video_path: Union[str, pathlib.Path], top_k: int = 3) -> list[Prediction]:
        """Run v4 inference and return top-k Prediction items on the 0-100 confidence scale."""
        video_tensor = self.preprocess_video(video_path).to(self.device)
        probabilities = self.classifier(video_tensor).softmax(dim=-1)[0]
        values, indices = probabilities.topk(min(top_k, len(self.classes)))
        return [
            Prediction(label=self.classes[i], confidence=round(v * 100, 2))
            for i, v in zip(indices.tolist(), values.tolist())
        ]
