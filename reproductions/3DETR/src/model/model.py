import torch
from torch import nn

from .config import EncoderConfig
from .encoder import TransformerEncoder


class ThreeDETR(nn.Module):
    """3DETR scaffold that currently takes point embeddings as input."""

    def __init__(self, encoder_config: EncoderConfig):
        super().__init__()
        self.encoder = TransformerEncoder(encoder_config)

    def forward(self, point_embeddings: torch.Tensor) -> torch.Tensor:
        # TODO: Downsample point cloud using abstraction Layer(s)
        encoded_points = self.encoder(point_embeddings)

        # TODO: Generate query embeddings & implement Decoder architecture
        model_output = encoded_points # placeholder

        return model_output
