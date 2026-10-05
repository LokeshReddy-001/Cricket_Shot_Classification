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
import torchvision.models as models

# Set seeds for reproducibility
set_seeds()

# Constants - Following Sensors CricShotClassify paper specifications
IMAGE_HEIGHT, IMAGE_WIDTH = 180, 180  # Paper Section 3.1: "180 × 180 px for custom model"
VGG_IMAGE_HEIGHT, VGG_IMAGE_WIDTH = 224, 224  # Standard VGG16 input size (for transfer learning)
SEQUENCE_LENGTH = 15  # Paper uses 15 frames per video
DATASET_DIR = "/home/st/common_dataset/CricShot10"

# Dataset classes (10 classes as per CricShot10 dataset)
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

def frames_extraction(video_path, use_vgg_size=False):
    """
    Extract frames from video and resize as per Sensors paper
    Extracts exactly 15 frames randomly sampled from the video
    
    Args:
        video_path: Path to video file
        use_vgg_size: If True, resize to 224x224 for VGG16, else 180x180 for custom/dilated CNN
    """
    frames_list = []
    video_reader = cv2.VideoCapture(video_path)
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Select image size based on model type
    img_height = VGG_IMAGE_HEIGHT if use_vgg_size else IMAGE_HEIGHT
    img_width = VGG_IMAGE_WIDTH if use_vgg_size else IMAGE_WIDTH
    
    if video_frames_count < SEQUENCE_LENGTH:
        # If video has fewer frames than needed, sample all and pad
        frame_indices = list(range(video_frames_count))
    else:
        # Random sampling as per paper - select 15 random frame indices
        frame_indices = sorted(random.sample(range(video_frames_count), SEQUENCE_LENGTH))
    
    for frame_idx in frame_indices:
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = video_reader.read()
        
        if not success:
            break
            
        # Resize based on model requirements
        resized_frame = cv2.resize(frame, (img_height, img_width))
        normalized_frame = resized_frame / 255.0  # Normalize to [0,1] range
        frames_list.append(normalized_frame)
    
    video_reader.release()
    
    # Pad with zeros if not enough frames
    while len(frames_list) < SEQUENCE_LENGTH:
        frames_list.append(np.zeros((img_height, img_width, 3)))
    
    return np.array(frames_list)

class SensorsCricketShotDataset(Dataset):
    """
    Dataset class following Sensors CricShotClassify paper data processing pipeline
    """
    def __init__(self, video_paths, labels, class_names, use_vgg_size=False):
        self.video_paths = video_paths
        self.labels = labels
        self.class_names = class_names
        self.use_vgg_size = use_vgg_size
        self.label_to_index = {label: idx for idx, label in enumerate(class_names)}
        
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = str(self.video_paths[idx])
        label = self.labels[idx]
        
        # Extract frames with appropriate size
        frames = frames_extraction(video_path, use_vgg_size=self.use_vgg_size)
        
        # Convert to tensor and rearrange dimensions
        # Shape: (sequence_length, channels, height, width)
        frames_tensor = torch.FloatTensor(frames).permute(0, 3, 1, 2)
        label_idx = self.label_to_index[label]
        
        return frames_tensor, label_idx

class BaseSensorsModel(pl.LightningModule):
    """
    Base PyTorch Lightning model class for Sensors CricShotClassify paper models
    Implements common training patterns with SGD optimizer as per paper
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.save_hyperparameters()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics storage
        self.train_accuracies = []
        self.val_accuracies = []
        
    def configure_optimizers(self):
        """Configure SGD optimizer as per paper specifications"""
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=0.0001,  # Paper uses 0.0001 learning rate
            momentum=0.9  # Paper uses 0.9 momentum
        )
        return optimizer
    
    def training_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == labels).float().mean()
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', accuracy, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == labels).float().mean()
        
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', accuracy, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': accuracy}

def create_time_distributed_vgg16(freeze_all=True, trainable_layers=0):
    """
    Create VGG16 model for time-distributed processing as per paper
    
    Args:
        freeze_all: Whether to freeze all layers
        trainable_layers: Number of final layers to make trainable (0, 4, or 8)
    
    Returns:
        VGG16 feature extractor without classifier
    """
    # Load pretrained VGG16
    vgg16 = models.vgg16(pretrained=True)
    
    # Remove classifier (keep only features)
    feature_extractor = vgg16.features
    
    if freeze_all and trainable_layers == 0:
        # Freeze all layers
        for param in feature_extractor.parameters():
            param.requires_grad = False
    elif trainable_layers > 0:
        # Freeze all layers first
        for param in feature_extractor.parameters():
            param.requires_grad = False
        
        # Make final layers trainable
        layers = list(feature_extractor.children())
        if trainable_layers == 4:
            # Make final 4 layers trainable (as per paper Model 1)
            for layer in layers[-4:]:
                for param in layer.parameters():
                    param.requires_grad = True
        elif trainable_layers == 8:
            # Make final 8 layers trainable (as per paper Model 2)
            for layer in layers[-8:]:
                for param in layer.parameters():
                    param.requires_grad = True
    
    return feature_extractor

class TimeDistributedWrapper(nn.Module):
    """
    Wrapper to apply a layer across time dimension
    Required for CNN feature extraction across video sequences
    """
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, channels, height, width)
        batch_size, sequence_length = x.size(0), x.size(1)
        
        # Reshape to (batch_size * sequence_length, channels, height, width)
        x = x.view(batch_size * sequence_length, x.size(2), x.size(3), x.size(4))
        
        # Apply layer
        x = self.layer(x)
        
        # Reshape back to include time dimension
        # Get the flattened feature size
        if len(x.shape) == 4:  # Conv output
            x = x.view(batch_size, sequence_length, x.size(1), x.size(2), x.size(3))
        else:  # Flattened output
            x = x.view(batch_size, sequence_length, -1)
            
        return x

def run_sensors_training(model_class, model_name, model_kwargs=None, batch_size=3, use_vgg_size=False):
    """
    Main training function following Sensors CricShotClassify paper methodology
    
    Args:
        model_class: The model class to instantiate
        model_name: Name for logging and saving
        model_kwargs: Additional arguments for model instantiation
        batch_size: Batch size (paper uses 3)
        use_vgg_size: Whether to use 224x224 for VGG16 models
    
    Returns:
        Training results and saved model path
    """
    if model_kwargs is None:
        model_kwargs = {}
    
    print(f"Starting training for {model_name}")
    print("="*60)
    
    # Create data splits
    print("Creating data splits...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_stratified_split(
        DATASET_DIR, test_size=0.2, val_size=0.15
    )
    
    print_split_info(y_train, y_val, y_test, class_names)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = SensorsCricketShotDataset(X_train, y_train, class_names, use_vgg_size=use_vgg_size)
    val_dataset = SensorsCricketShotDataset(X_val, y_val, class_names, use_vgg_size=use_vgg_size)
    test_dataset = SensorsCricketShotDataset(X_test, y_test, class_names, use_vgg_size=use_vgg_size)
    
    # Create dataloaders with batch_size=3 as per paper
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Initialize model
    model = model_class(num_classes=len(class_names), **model_kwargs)
    
    # Setup callbacks
    model_name_clean = model_name.lower().replace(' ', '-').replace('+', '-')
    
    checkpoint_callback = ModelCheckpoint(
        dirpath='models/',
        filename=f'sensors-{model_name_clean}-' + '{epoch:02d}-{val_acc:.4f}',
        monitor='val_acc',
        mode='max',
        save_top_k=1,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_acc',
        patience=5,  # Paper uses early stopping after 5 epochs
        mode='max',
        verbose=True
    )
    
    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=100,
        callbacks=[checkpoint_callback, early_stop_callback],
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=pl.loggers.TensorBoardLogger('lightning_logs/', name=f'sensors_{model_name_clean}'),
        # deterministic=True
    )
    
    # Train model
    print(f"Training {model_name}...")
    trainer.fit(model, train_loader, val_loader)
    
    # Load best model for evaluation
    best_model = model_class.load_from_checkpoint(
        checkpoint_callback.best_model_path,
        num_classes=len(class_names),
        **model_kwargs
    )
    
    # Evaluation
    print(f"Evaluating {model_name}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_model.to(device)
    
    results = evaluate_model(best_model, test_loader, class_names, device)
    
    # Print and save results
    print_evaluation_results(results, model_name, class_names)
    saved_file = save_results(results, model_name_clean)
    
    return {
        'results': results,
        'model_path': checkpoint_callback.best_model_path,
        'results_file': saved_file,
        'class_names': class_names
    }