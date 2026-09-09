import torch
from attention_pooling import AdditiveAttentionPooling

# dummy Bi-GRU output: batch of 4 videos, 30 timesteps, 256-dim vectors
dummy_input = torch.randn(4, 30, 256)

attention = AdditiveAttentionPooling(hidden_dim=256, attn_dim=128)

context_vector, attention_weights = attention(dummy_input)

print(context_vector.shape)         # expected: torch.Size([4, 256])
print(attention_weights.shape)      # expected: torch.Size([4, 30])
print(attention_weights.sum(dim=1)) # expected: ~1.0 for every row (softmax)
