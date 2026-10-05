import torch
import torch.nn as nn
from sensors_cricshot_common import (
    BaseSensorsModel, run_sensors_training,
    SEQUENCE_LENGTH, TimeDistributedWrapper
)

class DilatedCNNGRUModel(BaseSensorsModel):
    """
    Dilated CNN + GRU model as described in Sensors CricShotClassify paper
    Architecture based on Table 3 and Section 3.2 in the paper
    
    Uses dilated convolution with dilation rate 2 to capture larger receptive fields.
    Paper mentions this is useful for cricket shots where ball direction after hitting
    can be important for shot classification.
    
    Expected accuracy: ~83% based on paper results (Table 7)
    """
    def __init__(self, num_classes=10, sequence_length=15):
        super().__init__(num_classes)
        self.sequence_length = sequence_length
        
        # Dilated CNN feature extractor - following paper architecture (Table 3)
        # Input: 180x180x3, using dilation rate = 2 as specified in paper
        # Using valid padding as mentioned in Section 3.2
        self.dcnn = nn.Sequential(
            # First conv block: input (180,180,3) -> (176,176,96) -> (88,88,96)
            nn.Conv2d(3, 96, kernel_size=3, dilation=2, padding=0),  # valid padding
            nn.ReLU(),
            nn.BatchNorm2d(96),
            nn.MaxPool2d(2, 2),  # -> (88,88,96)
            
            # Second conv block: (88,88,96) -> (84,84,128) -> (40,40,128)
            nn.Conv2d(96, 128, kernel_size=3, dilation=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, dilation=2, padding=0),  # -> (80,80,128)
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),  # -> (40,40,128)
            
            # Third conv block: (40,40,128) -> (36,36,480) -> (16,16,480)
            nn.Conv2d(128, 480, kernel_size=3, dilation=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(480, 480, kernel_size=3, dilation=2, padding=0),  # -> (32,32,480)
            nn.ReLU(),
            nn.BatchNorm2d(480),
            nn.MaxPool2d(2, 2),  # -> (16,16,480)
            
            # Fourth conv block: (16,16,480) -> (12,12,768) -> (4,4,768)
            nn.Conv2d(480, 768, kernel_size=3, dilation=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(768, 768, kernel_size=3, dilation=2, padding=0),  # -> (8,8,768)
            nn.ReLU(),
            nn.BatchNorm2d(768),
            nn.MaxPool2d(2, 2),  # -> (4,4,768)
        )
        
        # Wrap DCNN for time-distributed processing
        self.time_distributed_dcnn = TimeDistributedWrapper(self.dcnn)
        self.time_distributed_flatten = TimeDistributedWrapper(nn.Flatten())
        
        # Calculate feature size after conv layers
        # Final output: (4, 4, 768) = 12,288 features (as per paper Table 4)
        self.feature_size = 4 * 4 * 768  # 12,288
        
        # GRU layer with 180 hidden units as per paper (Table 4)
        self.gru = nn.GRU(
            input_size=self.feature_size, 
            hidden_size=180, 
            num_layers=1,
            batch_first=True, 
            dropout=0.0
        )
        
        # Dense classifier as per paper (Table 4)
        self.classifier = nn.Sequential(
            nn.Linear(180, 512),
            nn.ReLU(),
            
            nn.Linear(512, 128),
            nn.ReLU(),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, channels, height, width)
        batch_size = x.size(0)
        
        # Process each frame through DCNN using time-distributed wrapper
        features = self.time_distributed_dcnn(x)
        
        # Flatten features for each time step
        features = self.time_distributed_flatten(features)
        
        # GRU processing
        # features shape: (batch_size, sequence_length, feature_size)
        gru_out, _ = self.gru(features)
        
        # Use last output for classification
        last_output = gru_out[:, -1, :]
        
        # Classification through dense layers
        output = self.classifier(last_output)
        return output

def main():
    """
    Main training function for Dilated CNN-GRU model
    Target accuracy: ~83% as reported in paper Table 7
    """
    return run_sensors_training(
        DilatedCNNGRUModel, 
        "Dilated CNN-GRU", 
        {"sequence_length": SEQUENCE_LENGTH},
        batch_size=3
    )

if __name__ == "__main__":
    results = main()
    print(f"\nDilated CNN-GRU training completed!")
    print(f"Results saved to: {results['results_file']}")
    print(f"Model saved to: {results['model_path']}")