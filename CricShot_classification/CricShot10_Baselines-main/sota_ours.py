import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import math
import numpy as np
import pathlib
from torchvision.models import efficientnet_b0, resnet50
from common.data_splitter import create_stratified_split, print_split_info
from common.evaluation_utils import evaluate_model, save_results, print_evaluation_results
from common.seeding import set_seeds

from improved_cricket_dataset import ImprovedCricketDataset

import cv2
import torchvision.transforms as transforms

set_seeds()

class SpatialAttention(nn.Module):
    """Simple spatial attention mechanism"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 8),
            nn.ReLU(),
            nn.Linear(feature_dim // 8, feature_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: (B*T, C, H, W)
        attention_weights = self.attention(x).unsqueeze(-1).unsqueeze(-1)
        return x * attention_weights

class TemporalAttention(nn.Module):
    """Simple temporal attention mechanism"""
    
    def __init__(self, feature_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        # x: (B, T, D)
        attention_weights = self.attention(x)  # (B, T, 1)
        attended_features = (x * attention_weights).sum(dim=1)  # (B, D)
        return attended_features, attention_weights

class ImprovedSOTAModel(pl.LightningModule):
    """Improved SOTA model that fixes issues from the original"""
    
    def __init__(self, 
                 num_classes=10,
                 learning_rate=1e-3,
                 weight_decay=1e-4,
                 backbone='efficientnet',  # 'efficientnet' or 'resnet50'
                 temporal_dim=256,
                 n_frames=30):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.n_frames = n_frames
        
        # Choose backbone
        if backbone == 'efficientnet':
            self.backbone = efficientnet_b0(weights='IMAGENET1K_V1')
            self.feature_dim = 1280
            self.backbone.classifier = nn.Identity()
        else:  # resnet50
            self.backbone = resnet50(weights='IMAGENET1K_V1')
            self.feature_dim = 2048
            self.backbone.fc = nn.Identity()
        
        # Spatial attention
        self.spatial_attention = SpatialAttention(self.feature_dim)
        
        # Temporal modeling - simple but effective
        self.temporal_encoder = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=temporal_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )
        
        # Temporal attention
        self.temporal_attention = TemporalAttention(temporal_dim * 2)  # *2 for bidirectional
        
        # Classification head - simpler but effective
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(temporal_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
        # Loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Class weights for handling imbalanced data
        self.register_buffer('class_weights', torch.ones(num_classes))
    
    def forward(self, x):
        # x shape: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        
        # Reshape to process all frames through backbone
        x = x.view(B * T, C, H, W)
        
        # Extract spatial features
        spatial_features = self.backbone(x)  # (B*T, feature_dim)
        
        # Apply spatial attention
        spatial_features = self.spatial_attention(spatial_features.unsqueeze(-1).unsqueeze(-1))
        spatial_features = spatial_features.squeeze(-1).squeeze(-1)  # (B*T, feature_dim)
        
        # Reshape back to temporal format
        temporal_features = spatial_features.view(B, T, self.feature_dim)  # (B, T, feature_dim)
        
        # Temporal encoding with GRU
        temporal_output, _ = self.temporal_encoder(temporal_features)  # (B, T, temporal_dim*2)
        
        # Temporal attention
        attended_features, attention_weights = self.temporal_attention(temporal_output)  # (B, temporal_dim*2)
        
        # Classification
        logits = self.classifier(attended_features)
        
        return logits
    
    def training_step(self, batch, batch_idx):
        videos, labels = batch
        logits = self(videos)
        
        # Weighted loss to handle class imbalance
        loss = F.cross_entropy(logits, labels, weight=self.class_weights, label_smoothing=0.1)
        
        # Accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        # Log metrics
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        videos, labels = batch
        logits = self(videos)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights, label_smoothing=0.1)
        
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': acc}
    
    def test_step(self, batch, batch_idx):
        videos, labels = batch
        logits = self(videos)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights, label_smoothing=0.1)
        
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels).float() / len(labels)
        
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', acc, on_step=False, on_epoch=True)
        
        return {'test_loss': loss, 'test_acc': acc, 'preds': preds, 'labels': labels}
    
    def configure_optimizers(self):
        # Simple but effective optimizer setup
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Simple step scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.5
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }
    
    def update_class_weights(self, train_loader):
        """Update class weights based on training data distribution"""
        class_counts = torch.zeros(self.num_classes)
        total_samples = 0
        
        for batch in train_loader:
            _, labels = batch
            for label in labels:
                class_counts[label] += 1
                total_samples += 1
        
        # Inverse frequency weighting
        class_weights = total_samples / (self.num_classes * class_counts)
        class_weights = class_weights / class_weights.sum() * self.num_classes  # Normalize
        
        self.class_weights = class_weights.to(self.device)
        print(f"Updated class weights: {class_weights}")

def main():
    """Main training function for improved SOTA model"""
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
    from pytorch_lightning.loggers import TensorBoardLogger
    
    # Configuration - more reasonable settings
    batch_size = 8  # Reasonable batch size
    n_frames = 30   # Good temporal coverage
    dataset_path = pathlib.Path('C:/Abhijeeth/CricShot_classification/cric_shot_10')
    
    # Create stratified splits
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_stratified_split(dataset_path)
    print_split_info(y_train, y_val, y_test, class_names)
    
    # Create datasets with improved preprocessing
    # Option 1: Aspect-ratio preserving dataset (RECOMMENDED - better than original)
    train_dataset = ImprovedCricketDataset(
        X_train, class_names, y_train, n_frames=n_frames, training=True,
        image_size=224, use_augmentation=True
    )
    val_dataset = ImprovedCricketDataset(
        X_val, class_names, y_val, n_frames=n_frames, training=False,
        image_size=224, use_augmentation=False
    )
    test_dataset = ImprovedCricketDataset(
        X_test, class_names, y_test, n_frames=n_frames, training=False,
        image_size=224, use_augmentation=False
    )
    
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    
    # Create model
    model = ImprovedSOTAModel(
        num_classes=len(class_names),
        learning_rate=1e-3,
        weight_decay=1e-4,
        backbone='efficientnet',
        n_frames=n_frames
    )
    
    # Update class weights based on training data
    model.update_class_weights(train_loader)
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',
        dirpath='models/',
        filename='improved-sota-{epoch:02d}-{val_acc:.4f}',
        save_top_k=3,
        mode='max',
        save_on_train_epoch_end=False
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
        mode='min',
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Setup trainer
    trainer = Trainer(
        max_epochs=30,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=TensorBoardLogger('lightning_logs/', name='improved_sota_cricket'),
        accelerator='auto',
        devices='auto',
        precision='16-mixed',
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        accumulate_grad_batches=4  # Effective batch size = 8 * 4 = 32
    )
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Train the model
    print("🚀 Starting Improved SOTA model training...")
    trainer.fit(model, train_loader, val_loader)
    
    # Test the best model
    print("🔍 Evaluating best model on test set...")
    test_results = trainer.test(model, test_loader, ckpt_path='best')
    
    # Load best model for detailed evaluation
    best_model = ImprovedSOTAModel.load_from_checkpoint(
        checkpoint_callback.best_model_path,
        num_classes=len(class_names),
        n_frames=n_frames
    )
    best_model.eval()
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_model = best_model.to(device)
    
    # Comprehensive evaluation
    results = evaluate_model(best_model, test_loader, class_names, device)
    
    # Print and save results
    print_evaluation_results(results, "Improved SOTA", class_names)
    save_results(results, "improved_sota")
    
    print("✅ Improved SOTA model training and evaluation completed!")

if __name__ == "__main__":
    main()