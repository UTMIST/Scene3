from dataclasses import dataclass


@dataclass
class EncoderConfig:
    num_encoder_layers: int = 3
    num_heads: int = 4
    hidden_dim: int = 256
    dim_feedforward: int = 128
