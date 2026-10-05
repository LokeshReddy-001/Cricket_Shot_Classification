import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ijercse_common import (
    BaseIJERCSEModel, run_ijercse_training,
    IMAGE_HEIGHT, IMAGE_WIDTH, SEQUENCE_LENGTH
)

class PatchEmbedding(nn.Module):
    """
    Vision Transformer Patch Embedding
    Splits image into patches and embeds them
    """
    def __init__(self, img_size=100, patch_size=20, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2  # 5x5 = 25 patches for 100x100 image with 20x20 patches
        
        self.projection = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
    def forward(self, x):
        # x shape: (batch_size, channels, height, width)
        x = self.projection(x)  # (batch_size, embed_dim, n_patches_sqrt, n_patches_sqrt)
        x = x.flatten(2)        # (batch_size, embed_dim, n_patches)
        x = x.transpose(1, 2)   # (batch_size, n_patches, embed_dim)
        return x

class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism for Vision Transformer
    """
    def __init__(self, embed_dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attention_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.projection_dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x)  # (batch_size, seq_len, embed_dim * 3)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        attention = self.attention_dropout(attention)
        
        # Apply attention to values
        out = torch.matmul(attention, v)  # (batch_size, num_heads, seq_len, head_dim)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        
        # Final projection
        out = self.projection(out)
        out = self.projection_dropout(out)
        
        return out

class TransformerBlock(nn.Module):
    """
    Transformer Encoder Block
    """
    def __init__(self, embed_dim=768, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # MLP
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # Self-attention with residual connection
        x = x + self.attention(self.norm1(x))
        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    """
    Vision Transformer implementation for single frame processing
    """
    def __init__(self, img_size=100, patch_size=20, in_channels=3, num_classes=10, 
                 embed_dim=768, num_heads=8, num_layers=6, dropout=0.1):
        super().__init__()
        self.patch_embedding = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        
        # Class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Positional embedding
        num_patches = self.patch_embedding.n_patches
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.transformer = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embedding(x)  # (batch_size, n_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch_size, n_patches + 1, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embedding
        x = self.pos_dropout(x)
        
        # Transformer blocks
        for transformer in self.transformer:
            x = transformer(x)
        
        x = self.norm(x)
        
        # Return class token representation
        return x[:, 0]  # (batch_size, embed_dim)

class ViTRNNModel(BaseIJERCSEModel):
    """
    Vision Transformer + RNN model as described in IJERCSE paper
    Architecture: ViT (per frame) -> RNN (temporal) -> Dense classifier
    """
    def __init__(self, num_classes=10, sequence_length=25):
        super().__init__(num_classes)
        self.sequence_length = sequence_length
        
        # ViT for frame-level features
        self.vit = VisionTransformer(
            img_size=100,
            patch_size=20,
            in_channels=3,
            embed_dim=384,  # Smaller for computational efficiency
            num_heads=6,
            num_layers=4,
            dropout=0.1
        )
        
        # RNN for temporal modeling
        self.rnn = nn.GRU(384, 512, num_layers=2, 
                         batch_first=True, dropout=0.5)
        
        # Dense output layers
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, channels, height, width)
        batch_size, sequence_length = x.size(0), x.size(1)
        
        # Process each frame through ViT
        frame_features = []
        for t in range(sequence_length):
            frame = x[:, t, :, :, :]  # (batch_size, channels, height, width)
            features = self.vit(frame)  # (batch_size, embed_dim)
            frame_features.append(features)
        
        # Stack frame features: (batch_size, sequence_length, embed_dim)
        sequence_features = torch.stack(frame_features, dim=1)
        
        # RNN processing
        rnn_out, _ = self.rnn(sequence_features)
        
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
        ViTRNNModel, 
        "IJERCSE Vision Transformer", 
        {"sequence_length": SEQUENCE_LENGTH}
    )

if __name__ == "__main__":
    main()