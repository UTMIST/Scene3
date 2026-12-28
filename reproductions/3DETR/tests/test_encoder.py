import torch

from src.model.config import EncoderConfig
from src.model.encoder import TransformerEncoder


def test_encoder_preserves_embedding_shape():
    """Check that the encoder preserves the batch, point, and embedding dimensions."""
    config = EncoderConfig()
    
    # Run the encoder in evaluation mode on two sets of 2,048 point embeddings.
    encoder = TransformerEncoder(config).eval()
    features = torch.zeros(2, 2048, config.hidden_dim)

    with torch.inference_mode():
        embeddings = encoder(features)

    assert embeddings.shape == (2, 2048, config.hidden_dim)


def test_encoder_backpropagates_finite_gradients():
    """Check gradient flow to the input and every trainable encoder parameter."""
    config = EncoderConfig()
    encoder = TransformerEncoder(config).train()
    # Generate seeded random embeddings with gradients enabled.
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(
        2, 16, config.hidden_dim, generator=generator, requires_grad=True
    )

    # Backpropagate the mean squared output.
    encoder(features).square().mean().backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert torch.count_nonzero(features.grad) > 0

    # Check that each trainable parameter has a finite gradient.
    for name, parameter in encoder.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(parameter.grad).all(), f"Non-finite gradient for {name}"
