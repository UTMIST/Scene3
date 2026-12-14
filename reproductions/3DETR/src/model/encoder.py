import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.num_heads,
                dim_feedforward=config.dim_feedforward,
                batch_first=True,  # Use (batch, points, features) layout.
                norm_first=True,  # Apply LayerNorm before attention and feed-forward blocks.
            )
            for _ in range(config.num_encoder_layers)
        ])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Encode point embeddings while preserving shape (batch, points, features)."""
        x = features

        for layer in self.layers:
            x = layer(x)

        return x
