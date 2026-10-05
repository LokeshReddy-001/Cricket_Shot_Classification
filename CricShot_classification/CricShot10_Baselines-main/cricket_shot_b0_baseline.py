import pathlib
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from common.seeding import set_seeds
from cricket_shot_kishore_common import (
    BaseCricketShotClassifier, create_gru_layers, create_classifier_head,
    create_optimizer_config, setup_data_and_loaders, main_training_loop
)

# Set seeds for reproducibility
set_seeds()

class CricketShotB0Classifier(BaseCricketShotClassifier):
    def __init__(self, learning_rate=1e-3, num_classes=10):
        super().__init__(learning_rate, num_classes)
        
        # Load pre-trained EfficientNet-B0 (matching original config)
        self.backbone = efficientnet_b0(pretrained=True)
        self.backbone.classifier = nn.Identity()  # Remove the final classifier
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Get the feature size from EfficientNet-B0
        self.feature_size = 1280  # EfficientNet-B0 output features
        
        # Temporal modeling with GRU (matching original config: [256, 128])
        self.gru1, self.gru2 = create_gru_layers(self.feature_size)
        
        # Classification head (matching original config)
        self.classifier = create_classifier_head(num_classes)
        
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
        return create_optimizer_config(self.parameters(), self.learning_rate, patience=5)

def main():
    # Set seeds for reproducibility
    set_seeds()
    
    # Constants (matching original config)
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
    model = CricketShotB0Classifier(learning_rate=learning_rate, num_classes=len(class_names))
    
    # Run main training loop
    results = main_training_loop(
        model, train_ds, val_ds, test_ds, class_names, 
        learning_rate, "b0", CricketShotB0Classifier
    )

if __name__ == "__main__":
    main()