"""Transformer stack and positional encodings for 3DETR.

Contents
--------
- PositionEmbeddingCoordsSine: turns x, y, z into a long sine/cosine pattern so
  attention can tell two places apart. No learnable parameters.
- TransformerEncoderLayer: self-attention plus a small feed-forward network, each
  wrapped in a residual and a LayerNorm.
- TransformerDecoderLayer: self-attention among the queries, then cross-attention
  from the queries onto the encoder features, same wrappers.
- TransformerEncoder: a stack of encoder layers.
- TransformerDecoder: a stack of decoder layers, able to return every layer's
  output because the loss supervises all of them.
- MaskedTransformerEncoder: the 3DETR-m encoder, which hides neighbourhoods and
  downsamples once.

Where this sits: stages two and three, after the pre-encoder has reduced the
scene to 2048 described locations.

Attention in one sentence: every point decides how relevant every other point is
and takes a weighted average of their descriptions, comparing a learned query
against a learned key and averaging the values. Attention knows nothing about
distance, which is why the positional encoding exists.

    encoder: all 2048 locations attend to each other
    decoder: queries attend to each other, then to those 2048 locations

Adapted from facebookresearch/3DETR (Apache-2.0) at commit a5d1aad, files
models/transformer.py and models/position_embedding.py, which derive from DETR.
Two upstream differences: positional encodings are added inside attention (query
and key, never value), and the layers are pre-LayerNorm by default.

Tensor convention: (seq, batch, channel) throughout, because that is what
nn.MultiheadAttention expects. Coordinates stay (B, N, 3).
"""

from typing import Optional, Union

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from src.model.layers import (
    ACTIVATION_DICT,
    NORM_DICT,
    WEIGHT_INIT_DICT,
    get_clones,
)
from src.utils.pc_util import PointRange, shift_scale_points

__all__ = [
    "PositionEmbeddingCoordsSine",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
    "TransformerEncoder",
    "TransformerDecoder",
    "MaskedTransformerEncoder",
]

# Attention here is not batch-first, so sequences are (s, b, d) for the
# encoder and (t, b, d) for the decoder; 3DETR transposes its (b, n, d)
# point descriptors on the way in and out of each stack.  Masks come in two
# flavours: a boolean key-padding mask of shape (b, s) that hides whole
# points, and a mask over the attention matrix itself, which upstream tiles to
# (b * heads, s, s).
# The attention weights are None when return_attn_weights is off, which is the
# default: nn.MultiheadAttention returns them only on request.
#
# They are declared "bh" rather than "b*heads" because jaxtyping can only
# evaluate a product axis in a return type when every axis it names is bound by
# an argument, and "heads" is not an argument.  bh is the flattened
# batch-times-heads axis nn.MultiheadAttention actually works in.
EncoderLayerReturn = Union[
    Float[Tensor, "s b d"],
    tuple[Float[Tensor, "s b d"], Optional[Float[Tensor, "bh s s"]]],
]
DecoderLayerReturn = Union[
    Float[Tensor, "t b d"],
    tuple[Float[Tensor, "t b d"], Optional[Float[Tensor, "bh t s"]]],
]
# The stacks pass coordinates straight through (possibly None) so callers
# can keep the points that belong to each returned descriptor.
# n_out is the point count after the optional interim downsampling. Using the
# same symbol in all three slots is the point: the returned coordinates,
# descriptors and indices describe the same n_out points, and that is only true
# because downsampling shrinks all three together.
EncoderStackReturn = tuple[
    Optional[Float[Tensor, "b n_out 3"]],
    Float[Tensor, "n_out b d"],
    Optional[Int[Tensor, "b n_out"]],
]
# Either the final layer only, (t, b, d), or every layer, (l, t, b, d).
DecoderStackReturn = tuple[
    Union[Float[Tensor, "t b d"], Float[Tensor, "l t b d"]],
    Optional[Float[Tensor, "l bh t s"]],
]


# --------------------------------------------------------------------------
# Positional encodings
# --------------------------------------------------------------------------
class PositionEmbeddingCoordsSine(nn.Module):
    """Positional encoding of 3D coordinates.

    Where: applied to the encoder's points and again to the queries.

    Attention treats points as an unordered bag, so position has to be written into
    the numbers. With pos_type="fourier" (the 3DETR default) the three coordinates
    are normalised from the scene's min/max onto [0, 1], multiplied by a fixed random
    Gaussian matrix of shape (3, 128), and turned into [sin(2*pi*xB), cos(2*pi*xB)]:
    256 numbers, following Tancik et al. 2020,
    https://people.eecs.berkeley.edu/~bmild/fourfeat/. pos_type="sine" is the classic
    temperature-10000 encoding. Neither has learnable parameters, and forward runs
    under no_grad.

    The input is always 3 coordinates, never the 256-wide feature vector. It is a
    position, not a description.
    """

    def __init__(
        self,
        temperature: float = 10000,
        normalize: bool = False,
        scale: Optional[float] = None,
        pos_type: str = "fourier",
        d_pos: Optional[int] = None,
        d_in: int = 3,
        gauss_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * np.pi
        assert pos_type in ["sine", "fourier"]
        self.pos_type = pos_type
        self.scale = scale
        if pos_type == "fourier":
            assert d_pos is not None
            assert d_pos % 2 == 0
            # fixed random projection input_ch -> output_ch
            B = torch.empty((d_in, d_pos // 2)).normal_()
            B *= gauss_scale
            self.register_buffer("gauss_B", B)
            self.d_pos = d_pos

    def get_sine_embeddings(
        self,
        xyz: Float[Tensor, "b n d_in"],
        num_channels: int,
        input_range: PointRange,
    ) -> Float[Tensor, "b c n"]:
        # clone so the shift/scale does not touch the caller's tensor
        xyz = xyz.clone()

        if self.normalize:
            xyz = shift_scale_points(xyz, src_range=input_range)

        ndim = num_channels // xyz.shape[2]
        if ndim % 2 != 0:
            ndim -= 1
        # assign any remainder to the first coordinate, in steps of two
        rems = num_channels - (ndim * xyz.shape[2])

        assert (
            ndim % 2 == 0
        ), f"Cannot handle odd sized ndim={ndim} where num_channels={num_channels} and xyz={xyz.shape}"

        final_embeds = []
        prev_dim = 0

        for d in range(xyz.shape[2]):
            cdim = ndim
            if rems > 0:
                cdim += 2
                rems -= 2

            if cdim != prev_dim:
                dim_t = torch.arange(cdim, dtype=torch.float32, device=xyz.device)
                dim_t = self.temperature ** (2 * (dim_t // 2) / cdim)

            raw_pos = xyz[:, :, d]
            if self.scale:
                raw_pos = raw_pos * self.scale
            pos = raw_pos[:, :, None] / dim_t
            pos = torch.stack(
                (pos[:, :, 0::2].sin(), pos[:, :, 1::2].cos()), dim=3
            ).flatten(2)
            final_embeds.append(pos)
            prev_dim = cdim

        final_embeds = torch.cat(final_embeds, dim=2).permute(0, 2, 1)
        return final_embeds

    def get_fourier_embeddings(
        self,
        xyz: Float[Tensor, "b n d_in"],
        num_channels: Optional[int] = None,
        input_range: Optional[PointRange] = None,
    ) -> Float[Tensor, "b c n"]:
        if num_channels is None:
            num_channels = self.gauss_B.shape[1] * 2

        bsize, npoints = xyz.shape[0], xyz.shape[1]
        assert num_channels > 0 and num_channels % 2 == 0
        d_in, max_d_out = self.gauss_B.shape[0], self.gauss_B.shape[1]
        d_out = num_channels // 2
        assert d_out <= max_d_out
        assert d_in == xyz.shape[-1]

        xyz = xyz.clone()
        if self.normalize:
            xyz = shift_scale_points(xyz, src_range=input_range)

        xyz = xyz * 2 * np.pi
        xyz_proj = torch.mm(xyz.view(-1, d_in), self.gauss_B[:, :d_out]).view(
            bsize, npoints, d_out
        )
        final_embeds = [xyz_proj.sin(), xyz_proj.cos()]

        # batch x d_pos x npoints
        return torch.cat(final_embeds, dim=2).permute(0, 2, 1)

    def forward(
        self,
        xyz: Float[Tensor, "b n 3"],
        num_channels: Optional[int] = None,
        input_range: Optional[PointRange] = None,
    ) -> Float[Tensor, "b c n"]:
        assert isinstance(xyz, torch.Tensor)
        assert xyz.ndim == 3, f"xyz must be (B, N, 3), got {tuple(xyz.shape)}"
        # xyz is batch x npoints x 3
        if self.pos_type == "sine":
            with torch.no_grad():
                return self.get_sine_embeddings(xyz, num_channels, input_range)
        elif self.pos_type == "fourier":
            with torch.no_grad():
                return self.get_fourier_embeddings(xyz, num_channels, input_range)
        raise ValueError(f"Unknown {self.pos_type}")

    def extra_repr(self) -> str:
        st = f"type={self.pos_type}, scale={self.scale}, normalize={self.normalize}"
        if hasattr(self, "gauss_B"):
            st += f", gaussB={self.gauss_B.shape}"
        return st


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
class TransformerEncoderLayer(nn.Module):
    """Self-attention plus feed-forward, optionally pre-normalised.

    Where: one of the three identical-shaped blocks the encoder stacks. One
    block is: every point attends to every other, then each point is passed
    through a small network of its own. Pre-normalised means the rescaling step
    happens before each of those two rather than after, which keeps deep stacks
    trainable.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        dropout_attn: Optional[float] = None,
        activation: str = "relu",
        normalize_before: bool = True,
        norm_name: str = "ln",
        use_ffn: bool = True,
        ffn_use_bias: bool = True,
    ) -> None:
        super().__init__()
        if dropout_attn is None:
            dropout_attn = dropout
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout_attn)
        self.use_ffn = use_ffn
        if self.use_ffn:
            self.linear1 = nn.Linear(d_model, dim_feedforward, bias=ffn_use_bias)
            self.dropout = nn.Dropout(dropout, inplace=True)
            self.linear2 = nn.Linear(dim_feedforward, d_model, bias=ffn_use_bias)
            self.norm2 = NORM_DICT[norm_name](d_model)
            self.dropout2 = nn.Dropout(dropout, inplace=True)

        self.norm1 = NORM_DICT[norm_name](d_model)
        self.dropout1 = nn.Dropout(dropout, inplace=True)

        self.activation = ACTIVATION_DICT[activation]()
        self.normalize_before = normalize_before
        self.nhead = nhead

    def with_pos_embed(
        self, tensor: Float[Tensor, "s b d"], pos: Optional[Float[Tensor, "s b d"]]
    ) -> Float[Tensor, "s b d"]:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src: Float[Tensor, "s b d"],
        src_mask: Optional[Bool[Tensor, "bh s s"]] = None,
        src_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
    ) -> Float[Tensor, "s b d"]:
        q = k = self.with_pos_embed(src, pos)
        value = src
        src2 = self.self_attn(
            q, k, value=value, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout1(src2)
        # upstream references an undefined attribute here and would raise
        # AttributeError; normalising unconditionally is what post-LN means
        src = self.norm1(src)
        if self.use_ffn:
            src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
            src = src + self.dropout2(src2)
            src = self.norm2(src)
        return src

    def forward_pre(
        self,
        src: Float[Tensor, "s b d"],
        src_mask: Optional[Bool[Tensor, "bh s s"]] = None,
        src_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        return_attn_weights: bool = False,
    ) -> EncoderLayerReturn:
        src2 = self.norm1(src)
        value = src2
        q = k = self.with_pos_embed(src2, pos)
        src2, attn_weights = self.self_attn(
            q, k, value=value, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        if self.use_ffn:
            src2 = self.norm2(src)
            src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
            src = src + self.dropout2(src2)
        if return_attn_weights:
            return src, attn_weights
        return src

    def forward(
        self,
        src: Float[Tensor, "s b d"],
        src_mask: Optional[Bool[Tensor, "bh s s"]] = None,
        src_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        return_attn_weights: bool = False,
    ) -> EncoderLayerReturn:
        if self.normalize_before:
            return self.forward_pre(
                src, src_mask, src_key_padding_mask, pos, return_attn_weights
            )
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

    def extra_repr(self) -> str:
        st = ""
        if hasattr(self.self_attn, "dropout"):
            st += f"attn_dr={self.self_attn.dropout}"
        return st


class TransformerDecoderLayer(nn.Module):
    """Self-attention among the queries, then cross-attention onto the encoder.

    Where: one block of the decoder stack, holding two attention steps:

    1. query to query, so the slots divide the room up instead of two landing on the
       same chair. This is why no non-maximum suppression is needed later.
    2. query to the encoder's 2048 point descriptions, which serve as keys and
       values. This is how a query sitting at a coordinate reads the surface around
       it. Until this step the query carries only a position, which is why its
       positional encoding goes through an MLP first.

    Each layer owns its weights, so early ones can localise coarsely and later ones
    refine.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        dropout_attn: Optional[float] = None,
        activation: str = "relu",
        normalize_before: bool = True,
        norm_fn_name: str = "ln",
    ) -> None:
        super().__init__()
        if dropout_attn is None:
            dropout_attn = dropout
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm1 = NORM_DICT[norm_fn_name](d_model)
        self.norm2 = NORM_DICT[norm_fn_name](d_model)
        self.norm3 = NORM_DICT[norm_fn_name](d_model)
        self.dropout1 = nn.Dropout(dropout, inplace=True)
        self.dropout2 = nn.Dropout(dropout, inplace=True)
        self.dropout3 = nn.Dropout(dropout, inplace=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout, inplace=True)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.activation = ACTIVATION_DICT[activation]()
        self.normalize_before = normalize_before
        self.nhead = nhead

    def with_pos_embed(
        self, tensor: Float[Tensor, "t b d"], pos: Optional[Float[Tensor, "t b d"]]
    ) -> Float[Tensor, "t b d"]:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt: Float[Tensor, "t b d"],
        memory: Float[Tensor, "s b d"],
        tgt_mask: Optional[Bool[Tensor, "bh t t"]] = None,
        memory_mask: Optional[Bool[Tensor, "bh t s"]] = None,
        tgt_key_padding_mask: Optional[Bool[Tensor, "b t"]] = None,
        memory_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        query_pos: Optional[Float[Tensor, "t b d"]] = None,
        return_attn_weights: bool = False,
    ) -> DecoderLayerReturn:
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2, attn = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        if return_attn_weights:
            return tgt, attn
        return tgt, None

    def forward_pre(
        self,
        tgt: Float[Tensor, "t b d"],
        memory: Float[Tensor, "s b d"],
        tgt_mask: Optional[Bool[Tensor, "bh t t"]] = None,
        memory_mask: Optional[Bool[Tensor, "bh t s"]] = None,
        tgt_key_padding_mask: Optional[Bool[Tensor, "b t"]] = None,
        memory_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        query_pos: Optional[Float[Tensor, "t b d"]] = None,
        return_attn_weights: bool = False,
    ) -> DecoderLayerReturn:
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2, attn = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        if return_attn_weights:
            return tgt, attn
        return tgt, None

    def forward(
        self,
        tgt: Float[Tensor, "t b d"],
        memory: Float[Tensor, "s b d"],
        tgt_mask: Optional[Bool[Tensor, "bh t t"]] = None,
        memory_mask: Optional[Bool[Tensor, "bh t s"]] = None,
        tgt_key_padding_mask: Optional[Bool[Tensor, "b t"]] = None,
        memory_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        query_pos: Optional[Float[Tensor, "t b d"]] = None,
        return_attn_weights: bool = False,
    ) -> DecoderLayerReturn:
        if self.normalize_before:
            return self.forward_pre(
                tgt,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                pos,
                query_pos,
                return_attn_weights,
            )
        return self.forward_post(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            pos,
            query_pos,
            return_attn_weights,
        )


# --------------------------------------------------------------------------
# Stacks
# --------------------------------------------------------------------------
class TransformerEncoder(nn.Module):
    """Stack of encoder layers.

    Where: stage two. Three copies by default, each with its own weights.

    forward returns (xyz, features, inds), matching what
    Model3DETR.run_encoder unpacks.  xyz is passed through unchanged
    ((B, N, 3)) and inds is None because this encoder does not
    downsample.
    """

    def __init__(
        self,
        encoder_layer: nn.Module,
        num_layers: int,
        norm: Optional[nn.Module] = None,
        weight_init_name: str = "xavier_uniform",
    ) -> None:
        super().__init__()
        self.layers = get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self._reset_parameters(weight_init_name)

    def _reset_parameters(self, weight_init_name: str) -> None:
        func = WEIGHT_INIT_DICT[weight_init_name]
        for p in self.parameters():
            if p.dim() > 1:
                func(p)

    def forward(
        self,
        src: Float[Tensor, "s b d"],
        mask: Optional[
            Union[list[Bool[Tensor, "b s s"]], Bool[Tensor, "b s s"]]
        ] = None,
        src_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        xyz: Optional[Float[Tensor, "b n 3"]] = None,
        transpose_swap: bool = False,
    ) -> EncoderStackReturn:
        if transpose_swap:
            bs, c, h, w = src.shape
            src = src.flatten(2).permute(2, 0, 1)
            if pos is not None:
                pos = pos.flatten(2).permute(2, 0, 1)
        output = src
        orig_mask = mask
        if orig_mask is not None and isinstance(orig_mask, list):
            assert len(orig_mask) == len(self.layers)
        elif orig_mask is not None:
            orig_mask = [mask for _ in range(len(self.layers))]

        for idx, layer in enumerate(self.layers):
            if orig_mask is not None:
                mask = orig_mask[idx]
                # attention masks must be tiled to the head dimension
                bsz, n, n = mask.shape
                nhead = layer.nhead
                mask = mask.unsqueeze(1)
                mask = mask.repeat(1, nhead, 1, 1)
                mask = mask.view(bsz * nhead, n, n)
            output = layer(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                pos=pos,
            )

        if self.norm is not None:
            output = self.norm(output)

        if transpose_swap:
            output = output.permute(1, 2, 0).view(bs, c, h, w).contiguous()

        xyz_inds = None
        return xyz, output, xyz_inds


class TransformerDecoder(nn.Module):
    """Stack of decoder layers, optionally returning every intermediate output.

    Where: stage three, the last thing before the prediction heads.

    3DETR sets return_intermediate=True so the loss can supervise every
    layer, which is why the head input carries a leading stack dimension.
    """

    def __init__(
        self,
        decoder_layer: nn.Module,
        num_layers: int,
        norm_fn_name: Optional[str] = "ln",
        return_intermediate: bool = False,
        weight_init_name: str = "xavier_uniform",
    ) -> None:
        super().__init__()
        self.layers = get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = None
        if norm_fn_name is not None:
            self.norm = NORM_DICT[norm_fn_name](self.layers[0].linear2.out_features)
        self.return_intermediate = return_intermediate
        self._reset_parameters(weight_init_name)

    def _reset_parameters(self, weight_init_name: str) -> None:
        func = WEIGHT_INIT_DICT[weight_init_name]
        for p in self.parameters():
            if p.dim() > 1:
                func(p)

    def forward(
        self,
        tgt: Float[Tensor, "t b d"],
        memory: Float[Tensor, "s b d"],
        tgt_mask: Optional[Bool[Tensor, "bh t t"]] = None,
        memory_mask: Optional[Bool[Tensor, "bh t s"]] = None,
        tgt_key_padding_mask: Optional[Bool[Tensor, "b t"]] = None,
        memory_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        query_pos: Optional[Float[Tensor, "t b d"]] = None,
        transpose_swap: bool = False,
        return_attn_weights: bool = False,
    ) -> DecoderStackReturn:
        if transpose_swap:
            bs, c, h, w = memory.shape
            memory = memory.flatten(2).permute(2, 0, 1)  # bs, c, t -> t, b, c
            if pos is not None:
                pos = pos.flatten(2).permute(2, 0, 1)
        output = tgt

        intermediate = []
        attns = []

        for layer in self.layers:
            output, attn = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
                return_attn_weights=return_attn_weights,
            )
            if self.return_intermediate:
                intermediate.append(
                    self.norm(output) if self.norm is not None else output
                )
            if return_attn_weights:
                attns.append(attn)

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        attns = torch.stack(attns) if return_attn_weights else None

        if self.return_intermediate:
            return torch.stack(intermediate), attns

        return output, attns


class MaskedTransformerEncoder(TransformerEncoder):
    """Encoder that hides neighbourhoods from attention and downsamples once.

    Schedule, which is easy to get backwards:

        layer 1     2048 points, attention masked inside 0.16 m
        downsample  2048 -> 1024, set abstraction at 0.4 m
        layer 2     1024 points, masked inside 0.64 m
        layer 3     1024 points, masked inside 1.44 m

    Those are the thresholds in force, not the paper's. The first layer runs at full
    resolution and the halving happens after it. The masking is not for speed: it
    forces each point to be described from the room around it, a local bias borrowed
    from PointNet++, worth +9.5 AP50 on ScanNetV2 (37.5 -> 47.0), which is why this
    variant exists.

    Caveat when comparing against the paper: it names radii of 0.4, 0.8 and 1.2 m,
    but build_encoder stores their squares (0.16, 0.64, 1.44) while compute_mask
    compares those against unsquared torch.cdist distances. The thresholds actually
    applied are the squares, about ten times tighter than the paper suggests. This
    matches upstream.
    """

    def __init__(
        self,
        encoder_layer: nn.Module,
        num_layers: int,
        masking_radius: list[float],
        interim_downsampling: Optional[nn.Module],
        norm: Optional[nn.Module] = None,
        weight_init_name: str = "xavier_uniform",
    ) -> None:
        super().__init__(
            encoder_layer, num_layers, norm=norm, weight_init_name=weight_init_name
        )
        assert len(masking_radius) == num_layers
        self.masking_radius = masking_radius
        self.interim_downsampling = interim_downsampling

    def compute_mask(
        self,
        xyz: Float[Tensor, "b n 3"],
        radius: float,
        dist: Optional[Float[Tensor, "b n_prev n_prev"]] = None,
    ) -> tuple[Bool[Tensor, "b n n"], Float[Tensor, "b n n"]]:
        with torch.no_grad():
            if dist is None or dist.shape[1] != xyz.shape[1]:
                dist = torch.cdist(xyz, xyz, p=2)
            # True entries are excluded from attention, so points within the
            # radius cannot attend to each other
            mask = dist >= radius
        return mask, dist

    def forward(
        self,
        src: Float[Tensor, "s b d"],
        src_key_padding_mask: Optional[Bool[Tensor, "b s"]] = None,
        pos: Optional[Float[Tensor, "s b d"]] = None,
        xyz: Optional[Float[Tensor, "b n 3"]] = None,
        transpose_swap: bool = False,
    ) -> EncoderStackReturn:
        # There is no mask argument: this encoder builds one per layer from the
        # point distances below.
        if transpose_swap:
            bs, c, h, w = src.shape
            src = src.flatten(2).permute(2, 0, 1)
            if pos is not None:
                pos = pos.flatten(2).permute(2, 0, 1)

        output = src
        xyz_dist = None
        xyz_inds = None

        for idx, layer in enumerate(self.layers):
            mask = None
            if self.masking_radius[idx] > 0:
                mask, xyz_dist = self.compute_mask(
                    xyz, self.masking_radius[idx], xyz_dist
                )
                # tile to heads: (B, N, N) -> (B * nhead, N, N)
                bsz, n, n = mask.shape
                nhead = layer.nhead
                mask = mask.unsqueeze(1)
                mask = mask.repeat(1, nhead, 1, 1)
                mask = mask.view(bsz * nhead, n, n)

            output = layer(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                pos=pos,
            )

            if idx == 0 and self.interim_downsampling:
                # layer output is npoints x batch x channel
                output = output.permute(1, 2, 0)
                xyz, output, xyz_inds = self.interim_downsampling(xyz, output)
                output = output.permute(2, 0, 1)

        if self.norm is not None:
            output = self.norm(output)

        if transpose_swap:
            output = output.permute(1, 2, 0).view(bs, c, h, w).contiguous()

        return xyz, output, xyz_inds

    def extra_repr(self) -> str:
        radius_str = ", ".join(["%.2f" % (x) for x in self.masking_radius])
        return f"masking_radius={radius_str}"
