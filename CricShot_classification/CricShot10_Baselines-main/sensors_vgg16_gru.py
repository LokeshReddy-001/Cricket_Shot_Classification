import torch
import torch.nn as nn
import torchvision.models as models
from sensors_cricshot_common import (
    BaseSensorsModel, run_sensors_training,
    SEQUENCE_LENGTH, TimeDistributedWrapper, create_time_distributed_vgg16
)

class VGG16GRUModel(BaseSensorsModel):
    """
    VGG16 + GRU model as described in Sensors CricShotClassify paper
    
    This implements the transfer learning approach that achieved the best results.
    Multiple variants:
    1. VGG16 (all frozen) + GRU: ~86% accuracy (Table 8)
    2. VGG16 (final 4 layers trainable) + GRU: ~93% accuracy (Table 9, Model 1)
    3. VGG16 (final 8 layers trainable) + GRU: ~93% accuracy (Table 9, Model 2)
    """
    def __init__(self, num_classes=10, sequence_length=15, trainable_layers=0):
        super().__init__(num_classes)
        self.sequence_length = sequence_length
        self.trainable_layers = trainable_layers
        
        # Create VGG16 feature extractor
        # Paper uses VGG16 pretrained on ImageNet, removing fully connected layers
        if trainable_layers == 0:
            self.vgg16_features = create_time_distributed_vgg16(freeze_all=True, trainable_layers=0)
        else:
            self.vgg16_features = create_time_distributed_vgg16(freeze_all=False, trainable_layers=trainable_layers)
        
        # Wrap VGG16 for time-distributed processing
        self.time_distributed_vgg = TimeDistributedWrapper(self.vgg16_features)
        
        # Direct flattening of VGG16 features as per paper specification
        # VGG16 output is (5,5,512) after final maxpool for 180x180 input
        # 180÷32 = 5.625 → 5×5×512 = 12,800 features (no pooling as per paper)
        self.time_distributed_flatten = TimeDistributedWrapper(nn.Flatten())
        
        # Feature size for 180x180 input: 5×5×512 = 12,800 features
        self.feature_size = 5 * 5 * 512  # 12,800
        
        # GRU layer configuration based on paper Table 5
        if trainable_layers == 0:
            # Frozen VGG16 model (Table 8)
            gru_hidden_size = 128  # Based on paper architecture
        else:
            # Fine-tuned models (Table 5)
            gru_hidden_size = 128  # Both Model 1 and Model 2 use 128 hidden units
        
        self.gru = nn.GRU(
            input_size=self.feature_size,
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        
        # Dense classifier following paper Table 5
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden_size, 512),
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
        
        # Process each frame through VGG16 using time-distributed wrapper
        features = self.time_distributed_vgg(x)
        
        # Flatten features for each time step (no pooling as per paper)
        features = self.time_distributed_flatten(features)
        
        # GRU processing
        # features shape: (batch_size, sequence_length, feature_size)
        gru_out, _ = self.gru(features)
        
        # Use last output for classification
        last_output = gru_out[:, -1, :]
        
        # Classification through dense layers
        output = self.classifier(last_output)
        return output

def train_vgg16_frozen():
    """
    Train VGG16 (all frozen) + GRU model
    Target accuracy: ~86% as reported in paper Table 8
    """
    return run_sensors_training(
        VGG16GRUModel,
        "VGG16 Frozen GRU",
        {
            "sequence_length": SEQUENCE_LENGTH,
            "trainable_layers": 0
        },
        batch_size=3,
        use_vgg_size=False
    )

def train_vgg16_final4():
    """
    Train VGG16 (final 4 layers trainable) + GRU model
    Target accuracy: ~93% as reported in paper Table 9, Model 1
    """
    return run_sensors_training(
        VGG16GRUModel,
        "VGG16 Final4 GRU",
        {
            "sequence_length": SEQUENCE_LENGTH,
            "trainable_layers": 4
        },
        batch_size=3,
        use_vgg_size=False
    )

def train_vgg16_final8():
    """
    Train VGG16 (final 8 layers trainable) + GRU model
    Target accuracy: ~93% as reported in paper Table 9, Model 2
    """
    return run_sensors_training(
        VGG16GRUModel,
        "VGG16 Final8 GRU",
        {
            "sequence_length": SEQUENCE_LENGTH,
            "trainable_layers": 8
        },
        batch_size=3,
        use_vgg_size=False
    )

def main():
    """
    Main function to train all VGG16-GRU variants
    """
    print("Training all VGG16-GRU variants...")
    
    results = {}
    
    # Train frozen VGG16 model
    print("\n" + "="*60)
    print("Training VGG16 (Frozen) + GRU")
    print("="*60)
    results['frozen'] = train_vgg16_frozen()
    
    # Train VGG16 with final 4 layers trainable
    print("\n" + "="*60)
    print("Training VGG16 (Final 4 layers) + GRU")
    print("="*60)
    results['final4'] = train_vgg16_final4()
    
    # Train VGG16 with final 8 layers trainable
    print("\n" + "="*60)
    print("Training VGG16 (Final 8 layers) + GRU")
    print("="*60)
    results['final8'] = train_vgg16_final8()
    
    # Summary
    print("\n" + "="*60)
    print("VGG16-GRU TRAINING SUMMARY")
    print("="*60)
    
    for variant, result in results.items():
        accuracy = result['results']['accuracy']
        print(f"{variant:<15}: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return results

if __name__ == "__main__":
    results = main()
    print(f"\nAll VGG16-GRU variants training completed!")
    
    # Print individual results
    for variant, result in results.items():
        print(f"\n{variant.upper()} Results:")
        print(f"  Results file: {result['results_file']}")
        print(f"  Model file: {result['model_path']}")
        print(f"  Accuracy: {result['results']['accuracy']:.4f}")