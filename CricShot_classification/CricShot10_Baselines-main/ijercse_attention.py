import torch
import torch.nn as nn
import torch.nn.functional as F
from ijercse_common import (
    BaseIJERCSEModel, run_ijercse_training,
    SEQUENCE_LENGTH
)

class AttentionMechanism(nn.Module):
    """
    Attention mechanism for focusing on relevant temporal features
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for bidirectional
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, lstm_output):
        # lstm_output shape: (batch_size, sequence_length, hidden_dim * 2)
        batch_size, seq_len, hidden_dim = lstm_output.size()
        
        # Calculate attention scores
        attention_scores = self.attention(lstm_output)  # (batch_size, seq_len, 1)
        attention_scores = attention_scores.squeeze(2)  # (batch_size, seq_len)
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch_size, seq_len)
        
        # Apply attention weights
        attention_weights = attention_weights.unsqueeze(2)  # (batch_size, seq_len, 1)
        attended_output = torch.sum(lstm_output * attention_weights, dim=1)  # (batch_size, hidden_dim * 2)
        
        return attended_output, attention_weights.squeeze(2)

class AttentionNetworkModel(BaseIJERCSEModel):
    """
    Attention Networks model as described in IJERCSE paper
    Architecture: Conv layers -> Reshape -> Bidirectional LSTM with Attention -> Dense layers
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
        
        # Bidirectional LSTM as per paper
        self.lstm_hidden_dim = 512
        self.lstm = nn.LSTM(self.feature_size, self.lstm_hidden_dim, 
                           num_layers=2, batch_first=True, 
                           dropout=0.5, bidirectional=True)
        
        # Attention mechanism
        self.attention = AttentionMechanism(self.lstm_hidden_dim)
        
        # Dense classifier layers
        self.classifier = nn.Sequential(
            nn.Linear(self.lstm_hidden_dim * 2, 512),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.5),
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
        
        # Reshape back for LSTM: (batch_size, sequence_length, feature_size)
        features = features.view(batch_size, sequence_length, -1)
        
        # Bidirectional LSTM processing
        lstm_out, _ = self.lstm(features)
        
        # Apply attention mechanism
        attended_features, attention_weights = self.attention(lstm_out)
        
        # Classification
        output = self.classifier(attended_features)
        return output

def main():
    """
    Main training function following IJERCSE paper methodology
    """
    return run_ijercse_training(
        AttentionNetworkModel, 
        "IJERCSE Attention Networks", 
        {"sequence_length": SEQUENCE_LENGTH}
    )

if __name__ == "__main__":
    main()