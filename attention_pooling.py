import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttentionPooling(nn.Module):
    """
    Additive (Bahdanau-style) attention pooling layer.

    There is no decoder in this pipeline to generate a query at every
    step (unlike seq2seq translation), so we use a single learned query
    vector instead — shared across all videos, trained via backprop.
    The Bi-GRU outputs (Keys/Values) differ per video, so the resulting
    attention weights still end up video-specific even though the query
    itself never changes.

    Reduces the 30 temporal feature vectors from the Bi-GRU into a
    single context vector for the classifier.
    """

    def __init__(self, hidden_dim=256, attn_dim=128):
        super().__init__()

        # projects the Bi-GRU outputs (Keys) into attention space
        self.W_k = nn.Linear(hidden_dim, attn_dim)

        # projects the learned query into the same attention space
        self.W_q = nn.Linear(hidden_dim, attn_dim, bias=False)

        # learned query vector (not decoder-generated, shared across batch)
        self.query = nn.Parameter(torch.randn(hidden_dim))

        # scores each (query, key) pair down to a single number
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, gru_outputs):
        """
        gru_outputs shape:
        (B, 30, 256)
        returns:
        context_vector: (B, 256)
        attention_weights: (B, 30)   # kept for debugging/visualization
        """
        B, T, H = gru_outputs.shape

        # expand the single learned query to every item in the batch
        query = self.query.unsqueeze(0).expand(B, -1)  # (B, 256)

        # project query and keys into attention space
        q_proj = self.W_q(query).unsqueeze(1)   # (B, 1, attn_dim)
        k_proj = self.W_k(gru_outputs)          # (B, 30, attn_dim)

        # additive scoring: v_a . tanh(q + k)
        scores = self.v_a(torch.tanh(q_proj + k_proj))  # (B, 30, 1)
        scores = scores.squeeze(-1)                       # (B, 30)

        # softmax over the 30 timesteps -> weights sum to 1
        attention_weights = F.softmax(scores, dim=1)      # (B, 30)

        # weighted sum of the 30 vectors -> single context vector
        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),  # (B, 1, 30)
            gru_outputs                       # (B, 30, 256)
        ).squeeze(1)                          # (B, 256)

        return context_vector, attention_weights
