import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from temporal_model import TemporalEncoder


def test_temporal_encoder_shape():
    B, T, feature_dim = 4, 30, 1280

    dummy_input = torch.randn(B, T, feature_dim)
    encoder = TemporalEncoder()
    output = encoder(dummy_input)

    assert output.shape == (B, T, 256), f"Expected [{B}, {T}, 256], got {output.shape}"
    assert not torch.isnan(output).any(), "Output contains NaNs!"

    print("Input shape: ", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Output mean:", output.mean().item())
    print("Output std:", output.std().item())
    print("TemporalEncoder test passed")


if __name__ == "__main__":
    test_temporal_encoder_shape()