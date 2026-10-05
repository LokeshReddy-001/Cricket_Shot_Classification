import torch
import torch.nn as nn
from sensors_cricshot_common import (
    BaseSensorsModel, run_sensors_training,
    SEQUENCE_LENGTH, TimeDistributedWrapper
)

class CustomCNNGRUModel(BaseSensorsModel):
    """
    Custom CNN + GRU model as described in Sensors CricShotClassify paper
    Architecture based on Table 1 in the paper
    
    This implements the first approach mentioned in the paper before transfer learning.
    Expected accuracy: ~82% based on paper results (Table 7)
    """
    def __init__(self, num_classes=10, sequence_length=15):
        super().__init__(num_classes)
        self.sequence_length = sequence_length
        
        # Custom CNN feature extractor - following paper architecture (Table 1)
        # Input: 180x180x3 as per paper Section 3.1
        self.cnn = nn.Sequential(
            # First conv block: input (180,180,3) -> output (180,180,64) -> (90,90,64)
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),  # -> (90,90,64)
            
            # Second conv block: (90,90,64) -> (90,90,128) -> (45,45,128)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),  # -> (45,45,128)
            
            # Third conv block: (45,45,128) -> (45,45,256) -> (22,22,256)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(2, 2),  # -> (22,22,256)
            
            # Fourth conv block: (22,22,256) -> (22,22,384) -> (11,11,384)
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(384),
            nn.MaxPool2d(2, 2),  # -> (11,11,384)
            
            # Fifth conv block: (11,11,384) -> (11,11,480) -> (5,5,480)
            nn.Conv2d(384, 480, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(480, 480, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(480),
            nn.MaxPool2d(2, 2),  # -> (5,5,480)
        )
        
        # Wrap CNN for time-distributed processing
        self.time_distributed_cnn = TimeDistributedWrapper(self.cnn)
        self.time_distributed_flatten = TimeDistributedWrapper(nn.Flatten())
        
        # Calculate feature size after conv layers
        # Final output: (5, 5, 480) = 12,000 features (as mentioned in paper Table 2)
        self.feature_size = 5 * 5 * 480  # 12,000
        
        # GRU layer with 180 hidden units as per paper (Table 2)
        self.gru = nn.GRU(
            input_size=self.feature_size, 
            hidden_size=180, 
            num_layers=1,
            batch_first=True, 
            dropout=0.0  # Paper doesn't mention dropout in GRU
        )
        
        # Dense classifier as per paper (Table 2)
        self.classifier = nn.Sequential(
            nn.Linear(180, 512),
            nn.ReLU(),
            
            nn.Linear(512, 128),
            nn.ReLU(),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            
            nn.Linear(64, num_classes)  # Final output layer
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, channels, height, width)
        batch_size = x.size(0)
        
        # Process each frame through CNN using time-distributed wrapper
        features = self.time_distributed_cnn(x)
        
        # Flatten features for each time step
        features = self.time_distributed_flatten(features)
        
        # GRU processing
        # features shape: (batch_size, sequence_length, feature_size)
        gru_out, _ = self.gru(features)
        
        # Use last output for classification (as per paper)
        last_output = gru_out[:, -1, :]
        
        # Classification through dense layers
        output = self.classifier(last_output)
        return output

def main():
    """
    Main training function for Custom CNN-GRU model
    Target accuracy: ~82% as reported in paper Table 7
    """
    return run_sensors_training(
        CustomCNNGRUModel, 
        "Custom CNN-GRU", 
        {"sequence_length": SEQUENCE_LENGTH},
        batch_size=3  # Paper uses batch size of 3
    )

if __name__ == "__main__":
    results = main()
    print(f"\nCustom CNN-GRU training completed!")
    print(f"Results saved to: {results['results_file']}")
    print(f"Model saved to: {results['model_path']}")