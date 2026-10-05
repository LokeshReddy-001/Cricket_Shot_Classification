import torch
import torch.nn as nn
from ijercse_common import (
    BaseIJERCSEModel, run_ijercse_training,
    SEQUENCE_LENGTH
)

class CNNRNNModel(BaseIJERCSEModel):
    """
    CNN + RNN model as described in IJERCSE paper
    Architecture: Convolutional layers -> RNN -> Dense classifier
    """
    def __init__(self, num_classes=10, sequence_length=25):
        super().__init__(num_classes)
        self.sequence_length = sequence_length
        
        # CNN feature extractor - following paper architecture
        self.cnn = nn.Sequential(
            # First conv block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Second conv block  
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Third conv block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Fourth conv block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        # Calculate feature size after conv layers
        # 100x100 -> 50x50 -> 25x25 -> 12x12 -> 6x6
        self.feature_size = 256 * 6 * 6
        
        # RNN layers as per paper
        self.rnn = nn.GRU(self.feature_size, 512, num_layers=2, 
                         batch_first=True, dropout=0.5)
        
        # Dense classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, channels, height, width)
        batch_size = x.size(0)
        sequence_length = x.size(1)
        
        # Process each frame through CNN
        # Reshape: (batch_size * sequence_length, channels, height, width)
        x = x.view(batch_size * sequence_length, x.size(2), x.size(3), x.size(4))
        
        # Extract CNN features
        features = self.cnn(x)
        features = features.view(features.size(0), -1)  # Flatten
        
        # Reshape back: (batch_size, sequence_length, feature_size)
        features = features.view(batch_size, sequence_length, -1)
        
        # RNN processing
        rnn_out, _ = self.rnn(features)
        
        # Use last output for classification
        last_output = rnn_out[:, -1, :]
        
        # Classification
        output = self.classifier(last_output)
        return output

def main():
    """
    Main training function following IJERCSE paper methodology
    """
    return run_ijercse_training(
        CNNRNNModel, 
        "IJERCSE CNN+RNN", 
        {"sequence_length": SEQUENCE_LENGTH}
    )

if __name__ == "__main__":
    main()