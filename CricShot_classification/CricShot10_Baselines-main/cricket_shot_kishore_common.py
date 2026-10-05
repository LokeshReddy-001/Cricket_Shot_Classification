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
from sklearn.metrics import confusion_matrix, classification_report
import random
import pathlib
import cv2
import pandas as pd
from common.data_splitter import create_stratified_split, print_split_info
from common.evaluation_utils import evaluate_model, save_results, print_evaluation_results
from common.seeding import set_seeds


def format_frames(frame, output_size):
    """
    Pad and resize an image from a video (matching TensorFlow's resize_with_pad).
    This maintains aspect ratio and centers the image with padding.

    Args:
      frame: Image that needs to resized and padded.
      output_size: Pixel size of the output frame image (width, height).

    Return:
      Formatted frame with padding of specified output size.
    """
    h, w = frame.shape[:2]
    target_w, target_h = output_size
    
    # Calculate scaling factor to maintain aspect ratio
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize the frame
    resized_frame = cv2.resize(frame, (new_w, new_h))
    
    # Create a black canvas of target size
    padded_frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Calculate padding offsets to center the image
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    
    # Place the resized frame in the center of the canvas
    padded_frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_frame
    
    return padded_frame

def frames_from_video_file(video_path, n_frames, output_size=(224, 224), frame_step=1):
    """
    Extracts frames sequentially from the start of the video file, with a specified step between frames.
    Uses padding-based resizing to maintain aspect ratio.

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

    # Use padding-based formatting for all models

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
        
        video_frames = frames_from_video_file(
            video_path, self.n_frames, (self.input_size, self.input_size)
        )
        label = self.class_ids_for_name[class_name]
        
        # Transform frames
        transformed_frames = []
        for frame in video_frames:
            transformed_frame = self.transform(frame)
            transformed_frames.append(transformed_frame)
        
        frames_tensor = torch.stack(transformed_frames)
        return frames_tensor, torch.tensor(label, dtype=torch.long)

class BaseCricketShotClassifier(pl.LightningModule):
    """Base class for cricket shot classifiers with common training logic."""
    
    def __init__(self, learning_rate=1e-3, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss()
        
    def training_step(self, batch, batch_idx):
        frames, labels = batch
        logits = self(frames)
        loss = self.criterion(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
        
    def validation_step(self, batch, batch_idx):
        frames, labels = batch
        logits = self(frames)
        loss = self.criterion(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': acc}
        
    def test_step(self, batch, batch_idx):
        frames, labels = batch
        logits = self(frames)
        loss = self.criterion(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', acc, on_step=False, on_epoch=True)
        
        return {'test_loss': loss, 'test_acc': acc, 'preds': preds, 'labels': labels}

def create_gru_layers(feature_size):
    """Create standard GRU layers used across all models."""
    gru1 = nn.GRU(feature_size, 256, batch_first=True)
    gru2 = nn.GRU(256, 128, batch_first=True)
    return gru1, gru2

def create_classifier_head(num_classes):
    """Create standard classification head used across all models."""
    return nn.Sequential(
        nn.Linear(128, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, num_classes)
    )

def create_optimizer_config(parameters, learning_rate, patience=4):
    """Create optimizer and scheduler configuration."""
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.2, patience=patience, min_lr=5e-12
    )
    return {
        'optimizer': optimizer,
        'lr_scheduler': {
            'scheduler': scheduler,
            'monitor': 'val_loss'
        }
    }

def create_callbacks(model_name, monitor='val_acc'):
    """Create standard callbacks for training."""
    checkpoint_callback = ModelCheckpoint(
        monitor=monitor,
        dirpath='models/',
        filename=f'cricket-shot-{model_name}-{{epoch:02d}}-{{val_acc:.2f}}',
        save_top_k=1,
        mode='max'
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
        mode='min'
    )
    
    return checkpoint_callback, early_stop_callback

def create_trainer(model_name, max_epochs=20):
    """Create trainer with standard configuration."""
    checkpoint_callback, early_stop_callback = create_callbacks(model_name)
    
    trainer = Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=TensorBoardLogger('lightning_logs/', name=f'cricket_shot_{model_name}_baseline'),
        accelerator='auto',
        devices='auto',
        log_every_n_steps=10
    )
    
    return trainer, checkpoint_callback

def run_evaluation(model_class, checkpoint_path, test_dataloader, class_names, learning_rate, model_name):
    """Run comprehensive evaluation on the best model."""
    # Load best model for detailed evaluation
    best_model = model_class.load_from_checkpoint(
        checkpoint_path,
        learning_rate=learning_rate,
        num_classes=len(class_names)
    )
    best_model.eval()
    
    # Move model to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_model = best_model.to(device)
    
    # Use evaluation_utils for comprehensive evaluation
    results = evaluate_model(best_model, test_dataloader, class_names, device)
    
    # Print formatted results
    print_evaluation_results(results, f"Cricket-Shot {model_name}", class_names)
    
    # Save results to file
    save_results(results, f"cricket_shot_{model_name.lower().replace('-', '_')}")
    
    return results

def main_training_loop(model, train_dataloader, val_dataloader, test_dataloader, class_names, 
                      learning_rate, model_name, model_class):
    """Main training loop shared across all baselines."""
    # Create trainer
    trainer, checkpoint_callback = create_trainer(model_name)
    
    # Train the model
    trainer.fit(model, train_dataloader, val_dataloader)
    
    # Test the model
    test_results = trainer.test(model, test_dataloader)
    
    # Run comprehensive evaluation
    results = run_evaluation(
        model_class, checkpoint_callback.best_model_path, test_dataloader, 
        class_names, learning_rate, model_name
    )
    
    return results

def setup_data_and_loaders(dataset_path, num_frames, input_size, batch_size):
    """Setup data splits and create data loaders."""
    # Create stratified splits
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_stratified_split(dataset_path)
    print_split_info(y_train, y_val, y_test, class_names)
    
    # Create datasets
    train_dataset = CricketShotDataset(X_train, y_train, class_names, num_frames, input_size, training=True)
    val_dataset = CricketShotDataset(X_val, y_val, class_names, num_frames, input_size)
    test_dataset = CricketShotDataset(X_test, y_test, class_names, num_frames, input_size)

    # Create DataLoaders
    train_ds = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_ds = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_ds = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return (train_ds, val_ds, test_ds), class_names