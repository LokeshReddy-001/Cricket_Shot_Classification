"""
ABHI'S MODEL
------------
Self-contained inference implementation for CricShot.

Purpose:
    Load the trained CricShot checkpoint and classify
    a cricket video into the trained shot classes.

This file intentionally contains all project-specific
model and preprocessing code required for inference so
that it does not depend on internal project modules.
"""

import os
import sys
import time
import argparse
import pathlib
from typing import List, Dict, Tuple, Optional, Union

# Set OpenMP compatibility flag before importing torch/cv2 to prevent Windows DLL collision
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0


# ==============================================================================
# 1. CLASS DEFINITIONS & LABEL MAPPINGS
# ==============================================================================
# The exact 10 cricket shot classes used during training, sorted alphabetically.
# Alphabetical ordering was established during training dataset directory scanning:
# class_names = sorted([p.name for p in dataset_path.iterdir() if p.is_dir()])
CLASS_NAMES: List[str] = [
    'cover',       # Index 0: Cover Shot / Drive
    'defense',     # Index 1: Forward / Backward Defensive Shot
    'flick',       # Index 2: Flick Shot / Leg Glance
    'hook',        # Index 3: Hook Shot
    'late_cut',    # Index 4: Late Cut Shot
    'lofted',      # Index 5: Lofted Shot / Drive
    'pull',        # Index 6: Pull Shot
    'square_cut',  # Index 7: Square Cut Shot
    'straight',    # Index 8: Straight Drive
    'sweep'        # Index 9: Sweep Shot
]

# Clean human-readable display names for formatted reports
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    'cover': 'Cover',
    'defense': 'Defense',
    'flick': 'Flick',
    'hook': 'Hook',
    'late_cut': 'Late Cut',
    'lofted': 'Lofted',
    'pull': 'Pull',
    'square_cut': 'Square Cut',
    'straight': 'Straight',
    'sweep': 'Sweep'
}

# ImageNet normalization statistics (matches training configuration)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ==============================================================================
# 2. MODEL ARCHITECTURE ("ABHI'S MODEL")
# ==============================================================================

class SpatialAttention(nn.Module):
    """
    Channel-wise Spatial Attention Module (Squeeze-and-Excitation style).

    Purpose:
        Learns to re-calibrate spatial feature channels extracted by the backbone
        network by modeling inter-dependencies between channels. This highlights
        informative visual features (such as bat angle, ball trajectory, player stance)
        while suppressing background noise (crowd, pitch markings, advertisements).

    Mathematical formulation:
        Given an input feature tensor x of shape [B*T, C, 1, 1]:
        1. Squeeze: Global average pooling over spatial dimensions (identity here since H=W=1)
        2. Excitation: Bottleneck MLP with reduction ratio r=8:
           s = Sigmoid(W_2 * ReLU(W_1 * x))
           where W_1 reduces dim from C to C//8 (1280 -> 160)
           and W_2 restores dim from C//8 to C (160 -> 1280)
        3. Scale: y = x * s

    Input:
        x: Tensor of shape [B*T, feature_dim, 1, 1] (feature_dim = 1280)
    Output:
        Tensor of shape [B*T, feature_dim, 1, 1]
    """

    def __init__(self, feature_dim: int = 1280):
        super().__init__()
        reduction_dim = feature_dim // 8  # 1280 // 8 = 160
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, reduction_dim),
            nn.ReLU(),
            nn.Linear(reduction_dim, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B*T, C, H, W) where C=1280, H=1, W=1
        attention_weights = self.attention(x).unsqueeze(-1).unsqueeze(-1)  # (B*T, C, 1, 1)
        return x * attention_weights


class TemporalAttention(nn.Module):
    """
    Temporal Self-Attention Module for Sequence Aggregation.

    Purpose:
        Cricket shots evolve over time: setup/backlift -> impact -> follow-through.
        Not all 30 frames are equally informative; the moments around bat-ball
        contact and the follow-through angle carry the most discriminative information.
        This module calculates a learned scalar attention weight for each frame and
        aggregates the sequence into a single clip-level representation via a weighted sum.

    Mathematical formulation:
        Given temporal features H = [h_1, h_2, ..., h_T] of shape [B, T, D]:
        1. Energy computation: e_t = W_2 * ReLU(W_1 * h_t)  (shape [B, T, 1])
        2. Softmax normalization over temporal dimension T:
           alpha_t = exp(e_t) / sum_{tau=1}^{T} exp(e_tau)
        3. Attended clip feature:
           h_attended = sum_{t=1}^{T} (alpha_t * h_t)  (shape [B, D])

    Input:
        x: Temporal feature tensor of shape [B, T, D] where D = 512 (bidirectional GRU)
    Output:
        attended_features: Clip representation of shape [B, D]
        attention_weights: Frame importance weights of shape [B, T, 1] (sum to 1.0 along T)
    """

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        bottleneck_dim = feature_dim // 4  # 512 // 4 = 128
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape: (B, T, D)
        attention_weights = self.attention(x)                     # (B, T, 1)
        attended_features = (x * attention_weights).sum(dim=1)    # (B, D)
        return attended_features, attention_weights


class AbhisModel(nn.Module):
    """
    Abhi's Cricket Shot Classification Model.

    Complete, exact reproduction of the trained SOTA cricket shot model architecture.
    Consists of three major stages:
        1. Spatial Feature Extraction (EfficientNet-B0 + Spatial Channel Attention)
        2. Temporal Modeling (2-Layer Bidirectional GRU + Temporal Self-Attention)
        3. Classification Head (Multi-layer Perceptron with Dropout and ReLU)

    Tensor Flow and Dimensions:
        Input Video:             [B, T, 3, 224, 224]  (e.g., B=1, T=30)
          | (flatten to frames)
        Backbone Input:          [B*T, 3, 224, 224]   (30 frame images)
          | (EfficientNet-B0 features + avgpool + flatten)
        Spatial Features:        [B*T, 1280]
          | (Spatial Attention with channel re-weighting)
        Attended Spatial Feat:   [B*T, 1280]
          | (reshape back to video sequence)
        Temporal Input:          [B, T, 1280]         (Sequence of 30 vectors)
          | (2-layer Bidirectional GRU, hidden_size=256)
        Temporal Output:         [B, T, 512]          (256 forward + 256 backward)
          | (Temporal Attention weighted sum across T=30)
        Clip-level Feature:      [B, 512]
          | (Dropout 0.3 -> Linear 512->512 -> ReLU -> Dropout 0.2 -> Linear 512->10)
        Class Logits:            [B, 10]
          | (Softmax along class dimension)
        Class Probabilities:     [B, 10]
    """

    def __init__(self,
                 num_classes: int = 10,
                 temporal_dim: int = 256,
                 n_frames: int = 30):
        super().__init__()
        self.num_classes = num_classes
        self.temporal_dim = temporal_dim
        self.n_frames = n_frames
        self.feature_dim = 1280

        # Stage 1: Spatial Feature Extractor
        # EfficientNet-B0 pre-trained backbone; classification head replaced with Identity
        # to obtain 1280-dimensional feature embeddings per frame.
        self.backbone = efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity()

        # Channel-wise spatial attention applied to 1280-dim frame features
        self.spatial_attention = SpatialAttention(self.feature_dim)

        # Stage 2: Temporal Sequence Modeling
        # Bidirectional 2-layer GRU capturing sequential shot mechanics forward and backward
        # Input size: 1280 (spatial feature dimension)
        # Hidden size: 256 (bidirectional yields 256 * 2 = 512 output features per timestep)
        self.temporal_encoder = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=temporal_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )

        # Temporal attention mechanism to weight key frames (contact point, follow-through)
        self.temporal_attention = TemporalAttention(temporal_dim * 2)

        # Stage 3: Classification Head
        # Multi-layer perceptron mapping 512-dim clip representation to 10 shot classes
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(temporal_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

        # Register class_weights buffer to ensure 100% exact state_dict compatibility
        # with PyTorch Lightning checkpoints where class weights were registered.
        self.register_buffer('class_weights', torch.ones(num_classes))

    def forward(self,
                x: torch.Tensor,
                return_attention: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of Abhi's Model.

        Args:
            x: Input video tensor of shape [B, T, C, H, W]
               Typically [1, 30, 3, 224, 224] for a single video.
            return_attention: If True, returns (logits, temporal_attention_weights)

        Returns:
            logits: Unnormalized class scores of shape [B, num_classes]
            temporal_weights (optional): Frame attention weights of shape [B, T, 1]
        """
        B, T, C, H, W = x.shape

        # Step 1: Reshape video tensor into a batch of independent frames
        # Shape: [B * T, C, H, W] = [30, 3, 224, 224] for B=1, T=30
        frames_flat = x.view(B * T, C, H, W)

        # Step 2: Extract spatial feature representation for each frame
        # Shape: [B * T, 1280]
        spatial_features = self.backbone(frames_flat)

        # Step 3: Apply spatial channel attention
        # Spatial attention expects 4D tensor [B*T, 1280, 1, 1], scales channels, then squeezes back
        spatial_features = self.spatial_attention(spatial_features.unsqueeze(-1).unsqueeze(-1))
        spatial_features = spatial_features.squeeze(-1).squeeze(-1)  # [B * T, 1280]

        # Step 4: Reshape back into temporal sequence of feature vectors
        # Shape: [B, T, 1280]
        temporal_sequence = spatial_features.view(B, T, self.feature_dim)

        # Step 5: Encode temporal dynamics with Bidirectional GRU
        # Shape: [B, T, 512] (hidden_dim 256 * 2 directions)
        temporal_output, _ = self.temporal_encoder(temporal_sequence)

        # Step 6: Compute temporal attention and aggregate frames into clip vector
        # attended_features: [B, 512]
        # attention_weights: [B, T, 1]
        attended_features, attention_weights = self.temporal_attention(temporal_output)

        # Step 7: Final classification MLP
        # logits shape: [B, num_classes] (e.g., [1, 10])
        logits = self.classifier(attended_features)

        if return_attention:
            return logits, attention_weights
        return logits

    @classmethod
    def load_from_checkpoint(cls,
                             checkpoint_path: Union[str, pathlib.Path],
                             device: Optional[torch.device] = None) -> 'AbhisModel':
        """
        Instantiate Abhi's Model and load weights from a trained checkpoint file.

        Compatible with:
        - PyTorch Lightning checkpoint dictionaries (.ckpt with 'state_dict' key)
        - Standard PyTorch state dicts (.pt / .pth)

        Args:
            checkpoint_path: Path to checkpoint file
            device: Target torch device (CPU or CUDA). Defaults to auto-detection.

        Returns:
            Loaded AbhisModel instance in eval mode on target device.
        """
        checkpoint_path = pathlib.Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"[Abhi's Model Error] Checkpoint file not found: {checkpoint_path.resolve()}"
            )

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load checkpoint payload safely to CPU first
        try:
            payload = torch.load(str(checkpoint_path), map_location='cpu', weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"[Abhi's Model Error] Failed to load checkpoint file '{checkpoint_path}': {e}"
            )

        # Extract state dictionary
        if isinstance(payload, dict) and 'state_dict' in payload:
            state_dict = payload['state_dict']
            hparams = payload.get('hyper_parameters', {})
            num_classes = hparams.get('num_classes', 10)
            temporal_dim = hparams.get('temporal_dim', 256)
            n_frames = hparams.get('n_frames', 30)
        elif isinstance(payload, dict):
            state_dict = payload
            num_classes = 10
            temporal_dim = 256
            n_frames = 30
        else:
            raise ValueError(
                f"[Abhi's Model Error] Unexpected checkpoint payload type: {type(payload)}"
            )

        # Instantiate model architecture
        model = cls(
            num_classes=num_classes,
            temporal_dim=temporal_dim,
            n_frames=n_frames
        )

        # Load state dictionary with exact key verification
        load_result = model.load_state_dict(state_dict, strict=True)

        model.to(device)
        model.eval()
        return model


# ==============================================================================
# 3. VIDEO PROCESSING & PREPROCESSING PIPELINE
# ==============================================================================

def extract_frames_uniform(video_path: Union[str, pathlib.Path],
                           n_frames: int = 30) -> List[np.ndarray]:
    """
    Extract frames from a cricket video using uniform temporal sampling.

    Temporal Sampling Strategy:
        Rather than sampling only from the beginning or a fixed window, uniform sampling
        selects evenly-spaced frames spanning the entire video duration:
            indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
        This guarantees that every phase of the shot — the bowler's release, batsman's
        trigger movement, bat swing, ball impact, and follow-through — is represented.

    Edge Cases Handled:
        1. Non-existent file: Raises FileNotFoundError.
        2. Corrupted / unreadable file: Raises ValueError.
        3. Short video (total_frames < n_frames): Repeated frame padding to reach n_frames.
        4. Single frame read failure: Fallback to previous valid frame or neutral canvas.

    Args:
        video_path: Path to video file (.mp4, .avi, etc.)
        n_frames: Target frame count (training standard: 30)

    Returns:
        List of 30 RGB numpy frame arrays of shape (H, W, 3)
    """
    video_path = pathlib.Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(
            f"[Abhi's Model Error] Video file not found: {video_path.resolve()}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(
            f"[Abhi's Model Error] Unable to open video file: {video_path.resolve()}"
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # If OpenCV reports 0 frames, attempt sequential reading to measure frame count
    if total_frames <= 0:
        count = 0
        while True:
            ret, _ = cap.read()
            if not ret:
                break
            count += 1
        total_frames = count
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if total_frames <= 0:
        cap.release()
        raise ValueError(
            f"[Abhi's Model Error] Video contains 0 readable frames: {video_path.resolve()}"
        )

    # Calculate sampling indices
    if total_frames < n_frames:
        # Edge Case: Video is shorter than required 30 frames
        # Use all available frames and cyclically pad until reaching n_frames
        frame_indices = list(range(total_frames))
        while len(frame_indices) < n_frames:
            remaining = n_frames - len(frame_indices)
            frame_indices.extend(frame_indices[:remaining])
    else:
        # Standard Case: Evenly spaced uniform sampling across full video
        frame_indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)

    frames: List[np.ndarray] = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            # Convert BGR (OpenCV default) to RGB (PyTorch standard)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        else:
            # Fallback to the last successfully read frame if available
            if frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

    cap.release()

    # Final sanity check: Ensure exactly n_frames were gathered
    while len(frames) < n_frames:
        frames.append(frames[-1].copy() if frames else np.zeros((224, 224, 3), dtype=np.uint8))

    return frames[:n_frames]


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Get deterministic ImageNet preprocessing transforms for inference.

    Steps:
        1. ToPILImage(): Converts numpy (H, W, 3) to PIL Image.
        2. Resize((224, 224)): Resizes frame to EfficientNet-B0 standard input resolution.
        3. ToTensor(): Converts PIL Image to PyTorch Tensor in range [0.0, 1.0].
        4. Normalize(): Zero-centers and scales using ImageNet mean & std:
           mean = [0.485, 0.456, 0.406]
           std  = [0.229, 0.224, 0.225]

    Args:
        image_size: Spatial resolution (224x224)

    Returns:
        torchvision.transforms.Compose pipeline
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def preprocess_video(video_path: Union[str, pathlib.Path],
                     n_frames: int = 30,
                     image_size: int = 224) -> Tuple[torch.Tensor, List[np.ndarray]]:
    """
    Complete video loading and preprocessing pipeline.

    Input:
        Video file path on disk (.mp4, .avi, etc.)

    Output:
        video_tensor: Preprocessed tensor of shape [1, 30, 3, 224, 224]
        raw_frames: List of 30 extracted RGB numpy frames
    """
    raw_frames = extract_frames_uniform(video_path, n_frames=n_frames)
    pipeline = get_inference_transforms(image_size=image_size)

    # Transform each individual frame into normalized [3, 224, 224] tensor
    frame_tensors = [pipeline(frame) for frame in raw_frames]

    # Stack along temporal dimension: [30, 3, 224, 224]
    stacked = torch.stack(frame_tensors)

    # Add batch dimension: [1, 30, 3, 224, 224]
    video_tensor = stacked.unsqueeze(0)

    return video_tensor, raw_frames


# ==============================================================================
# 4. INFERENCE ENGINE & PREDICTION API
# ==============================================================================

def predict_video(video_path: Union[str, pathlib.Path],
                  checkpoint_path: Optional[Union[str, pathlib.Path]] = None,
                  model: Optional[AbhisModel] = None,
                  device: Optional[torch.device] = None,
                  n_frames: int = 30) -> Dict[str, Union[str, float, Dict[str, float], np.ndarray]]:
    """
    Run complete end-to-end inference on a single cricket video.

    Execution Flow:
        Video File
           |
        Uniform Frame Extraction (30 frames)
           |
        Image Normalization (RGB, 224x224, ImageNet mean/std)
           |
        Spatial Feature Extraction (EfficientNet-B0 + Spatial Attention)
           |
        Temporal Dynamics Modeling (Bidirectional GRU)
           |
        Temporal Self-Attention (Frame importance weighting)
           |
        Classification Head (MLP Logits)
           |
        Softmax Activation (Class Probabilities)

    Args:
        video_path: Path to input video file
        checkpoint_path: Path to model checkpoint (optional if model already provided)
        model: Pre-loaded AbhisModel instance (optional, created from checkpoint if None)
        device: Target execution device ('cuda' or 'cpu')
        n_frames: Number of frames to sample (default: 30)

    Returns:
        Dictionary containing:
        - 'video_path': str
        - 'predicted_shot': str (clean display name, e.g. "Cover")
        - 'predicted_class': str (raw class name, e.g. "cover")
        - 'confidence': float (probability between 0.0 and 1.0)
        - 'probabilities': Dict[str, float] (probabilities for all 10 classes)
        - 'inference_time': float (seconds)
        - 'attention_weights': np.ndarray of shape (30,)
        - 'device': str
    """
    start_time = time.perf_counter()

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model if not provided
    if model is None:
        if checkpoint_path is None:
            checkpoint_path = find_default_checkpoint()
            if checkpoint_path is None:
                raise ValueError("Supply a checkpoint path or put a 30-frame checkpoint in Models/.")
        model = AbhisModel.load_from_checkpoint(checkpoint_path, device=device)
    else:
        model.to(device)
        model.eval()

    # Preprocess video frames into tensor [1, 30, 3, 224, 224]
    video_tensor, _ = preprocess_video(video_path, n_frames=n_frames, image_size=224)
    video_tensor = video_tensor.to(device)

    # Model inference forward pass
    with torch.no_grad():
        logits, attn_weights = model(video_tensor, return_attention=True)
        # Apply Softmax to convert raw logits into probability distribution
        probabilities = F.softmax(logits, dim=-1)[0]  # Shape: [10]

    end_time = time.perf_counter()
    inference_time = end_time - start_time

    # Determine highest probability prediction
    top_prob, top_idx = torch.max(probabilities, dim=-1)
    predicted_class = CLASS_NAMES[top_idx.item()]
    predicted_shot = CLASS_DISPLAY_NAMES.get(predicted_class, predicted_class.title())

    # Build dictionary of all class probabilities
    probs_dict: Dict[str, float] = {}
    for idx, name in enumerate(CLASS_NAMES):
        probs_dict[name] = float(probabilities[idx].item())

    # Sort probabilities in descending order
    sorted_probs = dict(sorted(probs_dict.items(), key=lambda item: item[1], reverse=True))

    attention_np = attn_weights[0, :, 0].cpu().numpy()

    return {
        'video_path': str(video_path),
        'predicted_shot': predicted_shot,
        'predicted_class': predicted_class,
        'confidence': float(top_prob.item()),
        'probabilities': sorted_probs,
        'inference_time': inference_time,
        'attention_weights': attention_np,
        'device': str(device)
    }


def format_prediction_report(result: Dict[str, Union[str, float, Dict[str, float], np.ndarray]],
                             top_k: int = 10,
                             explain: bool = False) -> str:
    """
    Format inference result dictionary into a polished ASCII terminal report.

    Matches the user-specified output layout:
    ========================================
            ABHI'S MODEL
    ========================================
    Video: sample.mp4

    Predicted Shot : Cover
    Confidence     : 87.42%

    Class Probabilities:
    Cover          : 87.42%
    ...
    ----------------------------------------
    Inference Time : 0.XX seconds
    ========================================
    """
    video_name = pathlib.Path(result['video_path']).name
    predicted_shot = result['predicted_shot']
    confidence_pct = result['confidence'] * 100.0
    inference_time = result['inference_time']
    probs: Dict[str, float] = result['probabilities']

    lines = [
        "=" * 40,
        f"{'ABHIS MODEL':^40}",
        "=" * 40,
        "",
        f"Video: {video_name}",
        "",
        f"Predicted Shot : {predicted_shot}",
        f"Confidence     : {confidence_pct:.2f}%",
        "",
        "Class Probabilities:"
    ]

    # Print top-K class probabilities
    items = list(probs.items())[:top_k]
    for raw_name, prob in items:
        display_name = CLASS_DISPLAY_NAMES.get(raw_name, raw_name.title())
        lines.append(f"{display_name:<15}: {prob * 100.0:6.2f}%")

    lines.append("-" * 40)
    lines.append(f"Inference Time : {inference_time:.2f} seconds")
    lines.append(f"Device         : {result['device']}")

    if explain and 'attention_weights' in result:
        attn = result['attention_weights']
        top_frames = np.argsort(attn)[::-1][:5]
        lines.append("-" * 40)
        lines.append("Key Informative Frames (Temporal Attention):")
        for rank, f_idx in enumerate(top_frames, 1):
            lines.append(f"  Rank #{rank}: Frame {f_idx + 1:02d} / 30  (Weight: {attn[f_idx] * 100:.1f}%)")

    lines.append("=" * 40)

    return "\n".join(lines)


# ==============================================================================
# 5. COMMAND LINE INTERFACE (CLI)
# ==============================================================================

def find_default_checkpoint() -> Optional[pathlib.Path]:
    """Search for the best available trained checkpoint in the models directory."""
    models_dir = pathlib.Path(__file__).resolve().parent / "Models"
    for name in ("Model 10 - 1.ckpt", "Model 10 - 2.ckpt"):
        checkpoint = models_dir / name
        if checkpoint.is_file():
            return checkpoint
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Abhi's Model: Self-Contained Cricket Shot Classification Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python model_10_shared.py --video sample_videos/cover_sample.avi
  python model_10_shared.py --video path/to/shot.mp4 --checkpoint "Models/Model 10 - 1.ckpt"
  python model_10_shared.py --video path/to/shot.mp4 --explain --device cpu
        """
    )
    parser.add_argument(
        '--video', '-v',
        type=str,
        required=True,
        help="Path to input cricket shot video (.mp4, .avi, etc.)"
    )
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        default=None,
        help="Path to trained model checkpoint (.ckpt). If omitted, automatically selects best checkpoint."
    )
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help="Target execution device (default: auto)"
    )
    parser.add_argument(
        '--top-k', '-k',
        type=int,
        default=10,
        help="Number of top class probabilities to display (default: 10)"
    )
    parser.add_argument(
        '--explain', '-e',
        action='store_true',
        help="Display top informative video frames identified by temporal attention"
    )

    args = parser.parse_args()

    # Determine execution device
    if args.device == 'auto':
        target_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        target_device = torch.device(args.device)

    # Resolve checkpoint path
    if args.checkpoint is not None:
        ckpt_path = pathlib.Path(args.checkpoint)
        if not ckpt_path.exists():
            print(f"Error: Specified checkpoint does not exist: {ckpt_path.resolve()}", file=sys.stderr)
            sys.exit(1)
    else:
        default_ckpt = find_default_checkpoint()
        if default_ckpt is None:
            print(
                "Error: No checkpoint specified and no default checkpoint found in 'Models/'.\n"
                "Please specify a checkpoint using: --checkpoint path/to/checkpoint.ckpt",
                file=sys.stderr
            )
            sys.exit(1)
        ckpt_path = default_ckpt

    video_path = pathlib.Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path.resolve()}", file=sys.stderr)
        sys.exit(1)

    try:
        # Run inference
        result = predict_video(
            video_path=video_path,
            checkpoint_path=ckpt_path,
            device=target_device
        )

        # Print report
        report = format_prediction_report(
            result=result,
            top_k=args.top_k,
            explain=args.explain
        )
        print(report)

    except Exception as exc:
        print(f"\n[Abhi's Model Execution Error]: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
