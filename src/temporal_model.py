import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """
    Bidirectional GRU that models temporal dynamics across frames.

    Input:  [B, 30, 1280]  -- per-frame EfficientNet-B0 features
    Output: [B, 30, 256]   -- per-frame hidden states (128 fwd + 128 bwd)
    """

    def __init__(self, input_size=1280, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

    def forward(self, x):
        # x: [B, T, input_size]
        output, _ = self.gru(x)
        # output: [B, T, hidden_size * 2]
        return output