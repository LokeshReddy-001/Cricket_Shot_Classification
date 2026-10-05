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

# Constants
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
SEQUENCE_LENGTH = 25
DATASET_DIR = "/home/st/common_dataset/CricShot10"

# Update CLASSES_LIST to match the actual folder names in the dataset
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
    frames_list = []
    video_reader = cv2.VideoCapture(video_path)
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_frames_window = max(int(video_frames_count / SEQUENCE_LENGTH), 1)

    for frame_counter in range(SEQUENCE_LENGTH):
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        success, frame = video_reader.read()

        if not success:
            break

        # Crop the frame to the specified region
        cropped_frame = frame[120:600, 360:920]

        # Resize the cropped frame to the desired dimensions
        resized_frame = cv2.resize(cropped_frame, (IMAGE_HEIGHT, IMAGE_WIDTH))

        # Normalize the resized frame by dividing it by 255
        normalized_frame = resized_frame / 255.0

        # Convert BGR to RGB and change to CHW format for PyTorch
        rgb_frame = cv2.cvtColor(normalized_frame.astype(np.float32), cv2.COLOR_BGR2RGB)
        frames_list.append(rgb_frame)

    video_reader.release()
    return frames_list

def create_dataset():
    features = []
    labels = []
    video_files_paths = []

    for class_index, class_name in enumerate(CLASSES_LIST):
        print(f'Extracting Data of Class: {class_name}')
        files_list = os.listdir(os.path.join(DATASET_DIR, class_name))

        for file_name in files_list:
            video_file_path = os.path.join(DATASET_DIR, class_name, file_name)
            frames = frames_extraction(video_file_path)

            if len(frames) == SEQUENCE_LENGTH:
                features.append(frames)
                labels.append(class_index)
                video_files_paths.append(video_file_path)

    features = np.array(features)
    labels = np.array(labels)

    return features, labels, video_files_paths

class CricketShotDataset(Dataset):
    def __init__(self, features, labels, transform=None):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.transform = transform

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        sequence = self.features[idx]
        label = self.labels[idx]
        
        # Convert from THWC to TCHW format (Time, Channels, Height, Width)
        sequence = sequence.permute(0, 3, 1, 2)
        
        if self.transform:
            # Apply transforms to each frame in the sequence
            sequence = torch.stack([self.transform(frame) for frame in sequence])
        
        return sequence, label

class CricketShotDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=4, val_split=0.2, test_split=0.2):
        super().__init__()
        self.batch_size = batch_size
        self.val_split = val_split
        self.test_split = test_split
        
        # Data transforms
        self.transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def setup(self, stage=None):
        # Use stratified split from shared module
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_stratified_split(
            DATASET_DIR, 
            test_size=self.test_split, 
            val_size=self.val_split, 
        )
        
        # Print split information
        print_split_info(y_train, y_val, y_test, class_names)
        
        # Extract features for each split
        features_train = self._extract_features_from_paths(X_train)
        features_val = self._extract_features_from_paths(X_val)
        features_test = self._extract_features_from_paths(X_test)
        
        # Convert class names to indices
        labels_train = [class_names.index(class_name) for class_name in y_train]
        labels_val = [class_names.index(class_name) for class_name in y_val]
        labels_test = [class_names.index(class_name) for class_name in y_test]
        
        # Create datasets
        self.train_dataset = CricketShotDataset(features_train, labels_train, self.transform)
        self.val_dataset = CricketShotDataset(features_val, labels_val, self.transform)
        self.test_dataset = CricketShotDataset(features_test, labels_test, self.transform)
    
    def _extract_features_from_paths(self, video_paths):
        """Extract features from video file paths"""
        features = []
        for video_path in video_paths:
            frames = frames_extraction(str(video_path))
            if len(frames) == SEQUENCE_LENGTH:
                features.append(frames)
        return np.array(features)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)

class LRCNModel(pl.LightningModule):
    def __init__(self, num_classes=5, learning_rate=1e-3, l2_reg_strength=0.001):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.l2_reg_strength = l2_reg_strength
        
        # CNN feature extractor
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(4, 4)
        self.dropout1 = nn.Dropout(0.4)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(4, 4)
        self.dropout2 = nn.Dropout(0.4)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.4)
        
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout(0.4)
        
        # Calculate the size after convolutions
        # After conv1: 64x64 -> pool: 16x16
        # After conv2: 16x16 -> pool: 4x4  
        # After conv3: 4x4 -> pool: 2x2
        # After conv4: 2x2 -> pool: 1x1
        self.feature_size = 64 * 1 * 1  # 64 channels, 1x1 spatial
        
        # LSTM layer
        self.lstm = nn.LSTM(self.feature_size, 32, batch_first=True)
        
        # Output layer
        self.classifier = nn.Linear(32, num_classes)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics storage
        self.train_acc = []
        self.val_acc = []

    def forward(self, x):
        batch_size, seq_len, channels, height, width = x.size()
        
        # Reshape to process all frames together
        x = x.view(batch_size * seq_len, channels, height, width)
        
        # CNN feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(self.pool1(x))
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout2(self.pool2(x))
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout3(self.pool3(x))
        
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.dropout4(self.pool4(x))
        
        # Flatten spatial dimensions
        x = x.view(batch_size * seq_len, -1)
        
        # Reshape back to sequence format
        x = x.view(batch_size, seq_len, -1)
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)
        
        # Use the last output of LSTM
        x = lstm_out[:, -1, :]
        
        # Classification
        x = self.classifier(x)
        
        return x

    def training_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == labels).float().mean()
        
        # Log metrics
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
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', accuracy, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': accuracy}

    def test_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == labels).float().mean()
        
        # Log metrics
        self.log('test_loss', loss)
        self.log('test_acc', accuracy)
        
        return {'test_loss': loss, 'test_acc': accuracy, 'predictions': predicted, 'labels': labels}

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.l2_reg_strength)
        return optimizer

def main():
    # Create data module
    data_module = CricketShotDataModule(batch_size=4)
    
    # Create model
    model = LRCNModel(num_classes=len(CLASSES_LIST), learning_rate=1e-3)
    
    # Create callbacks
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=5,
        mode='min'
    )
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',
        mode='max',
        save_top_k=1,
        filename='best-cricket-model-{epoch:02d}-{val_acc:.2f}'
    )
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=20,
        callbacks=[early_stop_callback, checkpoint_callback],
        accelerator='auto',
        devices='auto',
        log_every_n_steps=10
    )
    
    # Train the model
    trainer.fit(model, data_module)
    
    # Test the model
    test_results = trainer.test(model, data_module)
    
    # Load best model for detailed evaluation
    best_model = LRCNModel.load_from_checkpoint(checkpoint_callback.best_model_path)
    best_model.eval()
    
    # Move model to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_model = best_model.to(device)
    
    # Setup data module and get test loader
    data_module.setup()
    test_loader = data_module.test_dataloader()
    
    # Use evaluation_utils for comprehensive evaluation
    results = evaluate_model(best_model, test_loader, CLASSES_LIST, device)
    
    # Print formatted results
    print_evaluation_results(results, "LRCN (Balaji)", CLASSES_LIST)
    
    # Save results to file
    save_results(results, "lrcn_balaji")

if __name__ == "__main__":
    main()