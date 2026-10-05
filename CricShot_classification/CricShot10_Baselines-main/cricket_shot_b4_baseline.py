import matplotlib.pyplot as plt
import numpy as np
import os
import PIL
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b4
from sklearn.metrics import confusion_matrix, classification_report
import random
import pathlib
import cv2
import pandas as pd
from common.data_splitter import create_stratified_split, print_split_info
from common.evaluation_utils import evaluate_model, save_results, print_evaluation_results
from common.seeding import set_seeds
from cricket_shot_kishore_common import setup_data_and_loaders, main_training_loop, create_optimizer_config, BaseCricketShotClassifier

# Set seeds for reproducibility
set_seeds()

def format_frames(frame, output_size):
    """
    Pad and resize an image from a video.

    Args:
      frame: Image that needs to resized and padded.
      output_size: Pixel size of the output frame image.

    Return:
      Formatted frame with padding of specified output size.
    """
    frame = cv2.resize(frame, output_size)
    return frame


def frames_from_video_file(video_path, n_frames, output_size=(224, 224), frame_step=1):
    """
    Extracts frames sequentially from the start of the video file, with a specified step between frames.

    Args:
      video_path: File path to the video.
      n_frames: Number of frames to be created per video file.
      output_size: Pixel size of the output frame image (height, width).
      frame_step: Number of frames to skip between extracted frames.

    Returns:
      A NumPy array of frames in the shape of (n_frames, height, width, channels).
    """
    result = []
    src = cv2.VideoCapture(str(video_path))

    src.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Start from the first frame

    # Attempt to read the first frame
    ret, frame = src.read()
    if ret:
        frame = format_frames(frame, output_size)
        result.append(frame)
    else:
        # If the first frame can't be read, append a zero frame and exit
        result.append(np.zeros((output_size[0], output_size[1], 3), dtype=np.uint8))

    # Read subsequent frames with the specified frame_step
    for _ in range(n_frames - 1):
        for _ in range(frame_step):
            ret, frame = src.read()
        if ret:
            frame = format_frames(frame, output_size)
            result.append(frame)
        else:
            # Append a zero-like frame if no more frames can be read
            result.append(np.zeros_like(result[0]))

    src.release()

    # Convert the list of frames to a NumPy array and adjust color channels from BGR to RGB
    result = np.array(result)[..., [2, 1, 0]]

    return result

class CricketShotDataset(Dataset):
    def __init__(self, video_paths, classes, class_names, n_frames, input_size=224, training=False):
        self.video_paths = video_paths
        self.classes = classes
        self.n_frames = n_frames
        self.training = training
        self.class_names = class_names
        self.input_size = input_size
        self.class_ids_for_name = dict((name, idx) for idx, name in enumerate(self.class_names))
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        class_name = self.classes[idx]
        
        video_frames = frames_from_video_file(video_path, self.n_frames, (self.input_size, self.input_size))
        label = self.class_ids_for_name[class_name]
        
        # Transform frames
        transformed_frames = []
        for frame in video_frames:
            transformed_frame = self.transform(frame)
            transformed_frames.append(transformed_frame)
        
        frames_tensor = torch.stack(transformed_frames)
        return frames_tensor, torch.tensor(label, dtype=torch.long)

class CricketShotB4Classifier(BaseCricketShotClassifier):
    def __init__(self, learning_rate=1e-3, num_classes=10):
        super().__init__(learning_rate, num_classes)
        self.save_hyperparameters()
        
        # Load pre-trained EfficientNet-B4 (matching original config)
        self.backbone = efficientnet_b4(pretrained=True)
        self.backbone.classifier = nn.Identity()  # Remove the final classifier
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Get the feature size from EfficientNet-B4
        self.feature_size = 1792  # EfficientNet-B4 output features
        
        # Temporal modeling with GRU (matching original config: [256, 128])
        self.gru1 = nn.GRU(self.feature_size, 256, batch_first=True)
        self.gru2 = nn.GRU(256, 128, batch_first=True)
        
        # Classification head (matching original config)
        self.classifier = nn.Sequential(
            nn.Linear(128, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),  # matching original dropout_rate
            nn.Linear(1024, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch_size, num_frames, channels, height, width)
        batch_size, num_frames, c, h, w = x.shape
        
        # Reshape to process all frames through backbone
        x = x.view(batch_size * num_frames, c, h, w)
        
        # Extract features using EfficientNet backbone
        features = self.backbone(x)  # (batch_size * num_frames, feature_size)
        
        # Reshape back to sequence format
        features = features.view(batch_size, num_frames, self.feature_size)
        
        # Process through GRU layers
        gru1_out, _ = self.gru1(features)
        gru2_out, _ = self.gru2(gru1_out)
        
        # Use the last output for classification
        last_output = gru2_out[:, -1, :]  # (batch_size, 128)
        
        # Final classification
        logits = self.classifier(last_output)
        
        return logits
        
        
    def configure_optimizers(self):
        return create_optimizer_config(self.parameters(), self.learning_rate, patience=4)

def main():
    # Set seeds for reproducibility
    set_seeds()
    
    # Constants (matching original B4 config)
    batch_size = 16  # from original config
    num_frames = 30  # from original config
    learning_rate = 1e-3  # from original config
    input_size = 224  # from original config
    dataset_path = pathlib.Path('/home/st/common_dataset/CricShot10')
    
    # Setup data and loaders
    (train_ds, val_ds, test_ds), class_names = setup_data_and_loaders(
        dataset_path, num_frames, input_size, batch_size
    )
    
    # Create model
    model = CricketShotB4Classifier(learning_rate=learning_rate, num_classes=len(class_names))
    
    # Run main training loop
    results = main_training_loop(
        model, train_ds, val_ds, test_ds, class_names, 
        learning_rate, "b4", CricketShotB4Classifier
    )

if __name__ == "__main__":
    main()