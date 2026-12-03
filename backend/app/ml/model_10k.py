"""Model definition and video preprocessing for the supplied Lightning checkpoint."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import efficientnet_b0


CLASSES = [
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep",
]
FRAME_COUNT = 20
IMAGE_SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 8), nn.ReLU(),
            nn.Linear(feature_dim // 8, feature_dim), nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.attention(x).unsqueeze(-1).unsqueeze(-1)
        return x * weights


class TemporalAttention(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4), nn.ReLU(),
            nn.Linear(feature_dim // 4, 1), nn.Softmax(dim=1),
        )

    def forward(self, x):
        weights = self.attention(x)
        return (x * weights).sum(dim=1), weights


class ImprovedSOTAModel(nn.Module):
    """Architecture matching the notebook's ImprovedSOTAModel checkpoint."""

    def __init__(self, num_classes: int = 10, temporal_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = 1280
        self.backbone = efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity()
        self.spatial_attention = SpatialAttention(self.feature_dim)
        self.temporal_encoder = nn.GRU(
            input_size=self.feature_dim, hidden_size=temporal_dim,
            num_layers=2, batch_first=True, dropout=0.2, bidirectional=True,
        )
        self.temporal_attention = TemporalAttention(temporal_dim * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(temporal_dim * 2, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, num_classes),
        )
        self.register_buffer("class_weights", torch.ones(num_classes))

    def forward(self, x):
        batch, frames, channels, height, width = x.shape
        features = self.backbone(x.reshape(batch * frames, channels, height, width))
        features = self.spatial_attention(features.unsqueeze(-1).unsqueeze(-1))
        features = features.squeeze(-1).squeeze(-1).reshape(batch, frames, self.feature_dim)
        encoded, _ = self.temporal_encoder(features)
        attended, _ = self.temporal_attention(encoded)
        return self.classifier(attended)


def sample_video(video_path: str, frame_count: int = FRAME_COUNT) -> torch.Tensor:
    """Decode a video and return normalized [1, frame_count, 3, 224, 224] frames."""
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("We couldn't read this video. Try an MP4, MOV, or AVI file.")

    frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_total <= 0:
        capture.release()
        raise ValueError("The video has no readable frames.")
    indices = np.linspace(0, frame_total - 1, frame_count, dtype=int)
    frames = []
    wanted = set(indices.tolist())
    position = 0
    while position <= indices[-1] and len(frames) < frame_count:
        ok, frame = capture.read()
        if not ok:
            break
        if position in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            frames.append((tensor - MEAN) / STD)
        position += 1
    capture.release()

    if len(frames) != frame_count:
        raise ValueError(f"This video is too short or damaged to sample {frame_count} frames. Try another clip.")
    return torch.stack(frames).unsqueeze(0)


def load_model(checkpoint_path: str, device: torch.device) -> ImprovedSOTAModel:
    model = ImprovedSOTAModel(num_classes=len(CLASSES))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint architecture mismatch. "
            f"Missing weights: {missing[:5]}; unexpected weights: {unexpected[:5]}"
        )
    return model.to(device).eval()
