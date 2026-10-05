import os
import cv2
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from common.data_splitter import create_stratified_split, print_split_info
from common.evaluation_utils import evaluate_model, save_results, print_evaluation_results
from common.seeding import set_seeds
import torchvision.transforms as transforms

# Set seeds for reproducibility
set_seeds()

# Constants - Following IJERCSE paper specifications
IMAGE_HEIGHT, IMAGE_WIDTH = 100, 100  # Paper uses 100x100px
SEQUENCE_LENGTH = 25
DATASET_DIR = "/home/st/common_dataset/CricShot10"

# Dataset classes (10 classes as per reference dataset)
CLASSES_LIST = [
    "cover",
    "defense", 
    "flick",
    "hook",
    "late_cut",
    "lofted",
    "pull",
    "square_cut",
    "straight",
    "sweep"
]

def frames_extraction(video_path):
    """
    Extract frames from video and resize to 100x100px as per paper
    """
    frames_list = []
    video_reader = cv2.VideoCapture(video_path)
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    
    skip_frames_window = max(int(video_frames_count/SEQUENCE_LENGTH), 1)
    
    for frame_counter in range(SEQUENCE_LENGTH):
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        success, frame = video_reader.read()
        
        if not success:
            break
            
        # Resize to 100x100 as specified in paper
        resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        normalized_frame = resized_frame / 255.0  # Normalize to [0,1] range
        frames_list.append(normalized_frame)
    
    video_reader.release()
    
    # Pad with zeros if not enough frames
    while len(frames_list) < SEQUENCE_LENGTH:
        frames_list.append(np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3)))
    
    return np.array(frames_list)

class CricketShotDataset(Dataset):
    """
    Dataset class following IJERCSE paper data processing pipeline
    """
    def __init__(self, video_paths, labels, class_names):
        self.video_paths = video_paths
        self.labels = labels
        self.class_names = class_names
        self.label_to_index = {label: idx for idx, label in enumerate(class_names)}
        
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = str(self.video_paths[idx])
        label = self.labels[idx]
        
        # Extract frames
        frames = frames_extraction(video_path)
        
        # Convert to tensor and rearrange dimensions
        # Shape: (sequence_length, channels, height, width)
        frames_tensor = torch.FloatTensor(frames).permute(0, 3, 1, 2)
        label_idx = self.label_to_index[label]
        
        return frames_tensor, label_idx

class BaseIJERCSEModel(pl.LightningModule):
    """
    Base PyTorch Lightning model class with common training patterns
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss()
        
    def training_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        preds = torch.argmax(outputs, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        preds = torch.argmax(outputs, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        return {'val_loss': loss, 'val_acc': acc}
    
    def configure_optimizers(self):
        # Adam optimizer as mentioned in paper
        return torch.optim.Adam(self.parameters(), lr=0.001, weight_decay=1e-5)

def create_data_splits():
    """
    Create stratified data splits using existing utility
    """
    return create_stratified_split(
        DATASET_DIR, test_size=0.15, val_size=0.15
    )

def create_datasets(X_train, y_train, X_val, y_val, X_test, y_test, class_names):
    """
    Create train, validation, and test datasets
    """
    train_dataset = CricketShotDataset(X_train, y_train, class_names)
    val_dataset = CricketShotDataset(X_val, y_val, class_names)
    test_dataset = CricketShotDataset(X_test, y_test, class_names)
    return train_dataset, val_dataset, test_dataset

def create_data_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
    """
    Create data loaders with specified batch size
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_loader, val_loader, test_loader

def create_callbacks(model_name):
    """
    Create standard callbacks for training
    """
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        mode='min',
        verbose=True
    )
    
    checkpoint = ModelCheckpoint(
        dirpath='models',
        filename=f'{model_name}-{{epoch:02d}}-{{val_acc:.4f}}',
        monitor='val_acc',
        mode='max',
        save_top_k=1,
        verbose=True
    )
    
    return early_stopping, checkpoint

def create_trainer(callbacks, max_epochs=20):
    """
    Create PyTorch Lightning trainer with standard configuration
    """
    return pl.Trainer(
        max_epochs=max_epochs,
        callbacks=callbacks,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        log_every_n_steps=10
    )

def evaluate_and_save_results(model, test_loader, class_names, model_name, checkpoint_path):
    """
    Evaluate model and save results using existing utilities
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    results = evaluate_model(model, test_loader, class_names, device)
    print_evaluation_results(results, model_name, class_names)
    results_file = save_results(results, model_name.lower().replace(' ', '_'))
    
    print(f"\n✅ {model_name} baseline completed!")
    print(f"Best model saved at: {checkpoint_path}")
    print(f"Results saved at: {results_file}")
    
    return results

def run_ijercse_training(model_class, model_name, model_kwargs=None):
    """
    Generic training function for IJERCSE models
    """
    if model_kwargs is None:
        model_kwargs = {}
        
    print(f"🚀 Starting {model_name} Cricket Shot Classification")
    print(f"Using dataset: {DATASET_DIR}")
    print(f"Classes: {CLASSES_LIST}")
    print(f"Image size: {IMAGE_HEIGHT}x{IMAGE_WIDTH} (as per paper)")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    
    # Create data splits
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_data_splits()
    print_split_info(y_train, y_val, y_test, class_names)
    
    # Create datasets and data loaders
    train_dataset, val_dataset, test_dataset = create_datasets(
        X_train, y_train, X_val, y_val, X_test, y_test, class_names
    )
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset
    )
    
    # Initialize model
    model = model_class(num_classes=len(class_names), **model_kwargs)
    
    # Create callbacks and trainer
    early_stopping, checkpoint = create_callbacks(model_name.lower().replace(' ', '-'))
    trainer = create_trainer([early_stopping, checkpoint])
    
    # Train the model
    print(f"\n🔥 Starting training...")
    trainer.fit(model, train_loader, val_loader)
    
    # Load best model for testing
    best_model = model_class.load_from_checkpoint(
        checkpoint.best_model_path,
        num_classes=len(class_names),
        **model_kwargs
    )
    
    # Evaluate and save results
    results = evaluate_and_save_results(
        best_model, test_loader, class_names, model_name, checkpoint.best_model_path
    )
    
    return results