"""Assembly of the 3DETR model.

Adapted from facebookresearch/3DETR (Apache-2.0) at commit a5d1aad, file
models/model_3detr.py. No argument parsing or logging lives here, so the model
can be imported from a notebook or an inference script.

Contents
--------
- PointCloudDims: type alias for a scene's [min, max] corners, in metres.
- BoxProcessor: turns what the heads predict into box corners in metres, the
  inverse of the annotation preparation used at training time.
- Model3DETR: the three stages plus the five prediction heads.
- build_preencoder, build_encoder, build_decoder, build_3detr: build the stages
  from an args object.

Pipeline, with B scenes of N=8192 points:

    (B, 8192, 6)   xyz + rgb
    -> furthest_point_sample     (B, 2048)       spread-out indices
    -> PointnetSAModuleVotes     (B, 256, 2048)  features, plus (B, 2048, 3)
    -> TransformerEncoder        (2048, B, 256)  self-attention over points
    -> TransformerDecoder        (256, B, 256)   self-, then cross-attention
    -> five heads                (l, B, 256, C)  one row per layer
    -> BoxProcessor              (B, 256, 8, 3)  corners in metres

The three stages, which the docstrings throughout src/ refer to by number:

    1  pre-encoder  ops.py, set_abstraction.py  dense cloud -> 2048 described points
    2  encoder      transformer.py              those 2048 attend to each other
    3  decoder      transformer.py              queries attend to them
       heads        here                       five predictions per query

The loss is not ported. It pairs predictions with ground truth by Hungarian
matching (weights 2, 1, 0, 0 on ScanNetV2, 3, 5, 1, 5 on SUN RGB-D), then ranks
centre L1 at 5, size L1 at 1, angle residual at 1, angle bin at 0.1 and semantic
class at 5, with unmatched queries learning only the background term.

Shapes alternate, which is the part worth memorising: clouds are (B, N, 3) with
features (B, C, N), the encoder runs as (N, B, C), the decoder as
(num_queries, B, C), and head outputs carry a leading layer axis.
"""

import math
from functools import partial

from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor

from src.dataset_config import DatasetConfig

from src.model.layers import GenericMLP
from src.model.ops import furthest_point_sample
from src.model.set_abstraction import PointnetSAModuleVotes
from src.model.transformer import (
    MaskedTransformerEncoder,
    PositionEmbeddingCoordsSine,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from src.utils.pc_util import scale_points, shift_scale_points

# A batch of point clouds and their per-batch extents: point_cloud_dims is
# always [min, max], each (B, 3) in metres.
PointCloudDims = list[Float[Tensor, "b 3"]]

__all__ = [
    "BoxProcessor",
    "Model3DETR",
    "build_preencoder",
    "build_encoder",
    "build_decoder",
    "build_3detr",
]


class BoxProcessor:
    """Turns head outputs into box corners, normalised and in metres.

    This is the inverse of annotation preparation: training maps each ground truth
    box onto the predicted quantities, and inference runs that mapping backwards
    here. If the two disagree the model trains happily and predicts boxes that are
    subtly wrong, so the convention is worth checking against real annotations.

    Per query the heads predict:

    - centre offset, (B, nq, 3) metres from the query point. Queries are scene
      points, so this offset is small and bounded, far easier to regress than an
      absolute coordinate.
    - size, (B, nq, 3) as a fraction of the scene extent.
    - angle, (B, nq, 12) bin logits plus (B, nq, 12) residuals: 12 bins of 30
      degrees, each residual bounded to half a bin. The head classifies which slice
      the box faces and regresses an offset from that slice's centre, trained on the
      true slice only, combined at inference as argmax centre + residual. ScanNetV2
      boxes are axis-aligned, so there the heads run but say nothing.
    - class logits, (B, nq, num_semcls + 1), the extra column being "no object".

    One query in a room spanning x [-3, 3], y [-1, 2.5], z [-6, 4] metres: query
    (0, 0, -2) with offset (0.1, 0.05, 0.2) gives centre (0.1, 0.05, -1.8); a size
    fraction (0.2, 0.15, 0.1) gives (1.2, 0.525, 1.0) metres; bin 3 of 12 is 90
    degrees, and a residual of 0.026 makes it 91.5.
    """

    def __init__(self, dataset_config: DatasetConfig) -> None:
        self.dataset_config = dataset_config

    def compute_predicted_center(
        self,
        center_offset: Float[Tensor, "b q 3"],
        query_xyz: Float[Tensor, "b q 3"],
        point_cloud_dims: PointCloudDims,
    ) -> tuple[Float[Tensor, "b q 3"], Float[Tensor, "b q 3"]]:
        # Where: first of the four heads. The query point is the anchor, so a
        # query sitting on the table's surface only has to move by half a
        # tabletop to reach the box centre.
        # the head predicts a bounded offset from the query point itself
        center_unnormalized = query_xyz + center_offset
        center_normalized = shift_scale_points(
            center_unnormalized, src_range=point_cloud_dims
        )
        return center_normalized, center_unnormalized

    def compute_predicted_size(
        self,
        size_normalized: Float[Tensor, "b q 3"],
        point_cloud_dims: PointCloudDims,
    ) -> Float[Tensor, "b q 3"]:
        # Where: second head. Scaling by the scene extent is what makes the
        # fraction meaningful, and the clamp stops a degenerate or empty point
        # cloud from producing a zero-size box.
        # the head predicts a fraction of the scene extent
        scene_scale = point_cloud_dims[1] - point_cloud_dims[0]
        scene_scale = torch.clamp(scene_scale, min=1e-1)
        size_unnormalized = scale_points(size_normalized, mult_factor=scene_scale)
        return size_unnormalized

    def compute_predicted_angle(
        self,
        angle_logits: Float[Tensor, "b q a"],
        angle_residual: Float[Tensor, "b q a"],
    ) -> Float[Tensor, "b q"]:
        # Where: third head. Classification over 12 bins, then a regression
        # inside the winning bin, which is why the same class is used to index
        # the residual rather than taking its argmax.
        if angle_logits.shape[-1] == 1:
            # datasets without rotation for instance no angle: keep the
            # predictions in the graph so DDP does not complain about unused
            # parameters
            angle = angle_logits * 0 + angle_residual * 0
            angle = angle.squeeze(-1).clamp(min=0)
        else:
            angle_per_cls = 2 * np.pi / self.dataset_config.num_angle_bin
            pred_angle_class = angle_logits.argmax(dim=-1).detach()
            angle_center = angle_per_cls * pred_angle_class
            angle = angle_center + angle_residual.gather(
                2, pred_angle_class.unsqueeze(-1)
            ).squeeze(-1)
            mask = angle > np.pi
            angle[mask] = angle[mask] - 2 * np.pi
        return angle

    def compute_objectness_and_cls_prob(
        self, cls_logits: Float[Tensor, "b q c"]
    ) -> tuple[Float[Tensor, "b q c_minus_1"], Float[Tensor, "b q"]]:
        # Where: after the semantic head, before NMS or top-k selection. The
        # last logit is the background class, so objectness is one minus its
        # probability rather than a max over classes.
        assert cls_logits.shape[-1] == self.dataset_config.num_semcls + 1
        cls_prob = torch.nn.functional.softmax(cls_logits, dim=-1)
        objectness_prob = 1 - cls_prob[..., -1]
        return cls_prob[..., :-1], objectness_prob

    def box_parametrization_to_corners(
        self,
        box_center_unnorm: Float[Tensor, "b q 3"],
        box_size_unnorm: Float[Tensor, "b q 3"],
        box_angle: Float[Tensor, "b q"],
    ) -> Float[Tensor, "b q 8 3"]:
        # Where: last step before the loss. Corners are what the Hungarian
        # matcher and the box IoU are computed on, both in metres.
        return self.dataset_config.box_parametrization_to_corners(
            box_center_unnorm, box_size_unnorm, box_angle
        )


class Model3DETR(nn.Module):
    """3DETR: a DETR-style detector over point clouds.

    High level pipeline, one forward pass:

    1. sample 2048 spread-out points and pool each neighbourhood into 256 numbers
       per point;
    2. encode them with self-attention, so each point knows the whole room;
    3. pick query points from the same coordinates, then positionally encode both
       sets;
    4. run the queries through a stack of decoder layers, self-attention and then
       cross-attention, to build a representation per slot;
    5. apply five heads to every query after every layer: centre, size, angle bin,
       angle residual, semantic class.

    Queries are scene points, not learned embeddings, and num_queries is a budget of
    object slots (256 for ScanNetV2, 128 for SUN RGB-D), not a count of objects.
    """

    def __init__(
        self,
        pre_encoder: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        dataset_config: DatasetConfig,
        encoder_dim: int = 256,
        decoder_dim: int = 256,
        position_embedding: str = "fourier",
        mlp_dropout: float = 0.3,
        num_queries: int = 256,
    ) -> None:
        super().__init__()
        self.pre_encoder = pre_encoder
        self.encoder = encoder
        if hasattr(self.encoder, "masking_radius"):
            # masked encoder already downsamples, so one hidden layer is enough
            hidden_dims = [encoder_dim]
        else:
            hidden_dims = [encoder_dim, encoder_dim]
        self.encoder_to_decoder_projection = GenericMLP(
            input_dim=encoder_dim,
            hidden_dims=hidden_dims,
            output_dim=decoder_dim,
            norm_fn_name="bn1d",
            activation="relu",
            use_conv=True,
            output_use_activation=True,
            output_use_norm=True,
            output_use_bias=False,
        )
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=decoder_dim, pos_type=position_embedding, normalize=True
        )
        self.query_projection = GenericMLP(
            input_dim=decoder_dim,
            hidden_dims=[decoder_dim],
            output_dim=decoder_dim,
            use_conv=True,
            output_use_activation=True,
            hidden_use_bias=True,
        )
        self.decoder = decoder
        self.build_mlp_heads(dataset_config, decoder_dim, mlp_dropout)

        self.num_queries = num_queries
        self.box_processor = BoxProcessor(dataset_config)

    def build_mlp_heads(
        self, dataset_config: DatasetConfig, decoder_dim: int, mlp_dropout: float
    ) -> None:
        mlp_func = partial(
            GenericMLP,
            norm_fn_name="bn1d",
            activation="relu",
            use_conv=True,
            hidden_dims=[decoder_dim, decoder_dim],
            dropout=mlp_dropout,
            input_dim=decoder_dim,
        )

        # +1 for background
        semcls_head = mlp_func(output_dim=dataset_config.num_semcls + 1)
        center_head = mlp_func(output_dim=3)
        size_head = mlp_func(output_dim=3)
        angle_cls_head = mlp_func(output_dim=dataset_config.num_angle_bin)
        angle_reg_head = mlp_func(output_dim=dataset_config.num_angle_bin)

        self.mlp_heads = nn.ModuleDict(
            [
                ("sem_cls_head", semcls_head),
                ("center_head", center_head),
                ("size_head", size_head),
                ("angle_cls_head", angle_cls_head),
                ("angle_residual_head", angle_reg_head),
            ]
        )

    def get_query_embeddings(
        self, encoder_xyz: Float[Tensor, "b n 3"], point_cloud_dims: PointCloudDims
    ) -> tuple[Float[Tensor, "b q 3"], Float[Tensor, "b c q"]]:
        # Queries are actual scene points, not learned embeddings: FPS runs on
        # the 3D coordinates. num_queries is the number of object slots the model
        # may fill, not a count of objects present.
        query_inds = furthest_point_sample(encoder_xyz, self.num_queries)
        query_inds = query_inds.long()
        query_xyz = [torch.gather(encoder_xyz[..., x], 1, query_inds) for x in range(3)]
        query_xyz = torch.stack(query_xyz)
        query_xyz = query_xyz.permute(1, 2, 0)  # (B, num_queries, 3)

        pos_embed = self.pos_embedding(query_xyz, input_range=point_cloud_dims)
        query_embed = self.query_projection(pos_embed)
        return query_xyz, query_embed

    def _break_up_pc(
        self, pc: Float[Tensor, "b n d"]
    ) -> tuple[Float[Tensor, "b n 3"], Optional[Float[Tensor, "b c n"]]]:
        # pc may contain colour and/or normals
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def run_encoder(self, point_clouds: Float[Tensor, "b n d"]) -> tuple[
        Float[Tensor, "b n_out 3"],
        Float[Tensor, "n_out b c"],
        Int[Tensor, "b n_out"],
    ]:
        xyz, features = self._break_up_pc(point_clouds)
        pre_enc_xyz, pre_enc_features, pre_enc_inds = self.pre_encoder(xyz, features)

        # nn.MultiheadAttention wants (seq, batch, channel)
        pre_enc_features = pre_enc_features.permute(2, 0, 1)

        enc_xyz, enc_features, enc_inds = self.encoder(
            pre_enc_features, xyz=pre_enc_xyz
        )
        if enc_inds is None:
            # no downsampling happened, so the pre-encoder indices are the indices
            enc_inds = pre_enc_inds
        else:
            # gather works whether the encoder used FPS or random sampling
            enc_inds = torch.gather(pre_enc_inds, 1, enc_inds.type(torch.int64))
        return enc_xyz, enc_features, enc_inds

    def get_box_predictions(
        self,
        query_xyz: Float[Tensor, "b q 3"],
        point_cloud_dims: PointCloudDims,
        box_features: Float[Tensor, "l q b c"],
    ) -> dict[str, Union[dict[str, Tensor], list[dict[str, Tensor]]]]:
        # (num_layers, B, C, num_queries) so the conv heads see channels first
        box_features = box_features.permute(0, 2, 3, 1)
        num_layers, batch, channel, num_queries = (
            box_features.shape[0],
            box_features.shape[1],
            box_features.shape[2],
            box_features.shape[3],
        )
        box_features = box_features.reshape(num_layers * batch, channel, num_queries)

        cls_logits = self.mlp_heads["sem_cls_head"](box_features).transpose(1, 2)
        center_offset = (
            self.mlp_heads["center_head"](box_features).sigmoid().transpose(1, 2) - 0.5
        )
        size_normalized = (
            self.mlp_heads["size_head"](box_features).sigmoid().transpose(1, 2)
        )
        angle_logits = self.mlp_heads["angle_cls_head"](box_features).transpose(1, 2)
        angle_residual_normalized = self.mlp_heads["angle_residual_head"](
            box_features
        ).transpose(1, 2)

        cls_logits = cls_logits.reshape(num_layers, batch, num_queries, -1)
        center_offset = center_offset.reshape(num_layers, batch, num_queries, -1)
        size_normalized = size_normalized.reshape(num_layers, batch, num_queries, -1)
        angle_logits = angle_logits.reshape(num_layers, batch, num_queries, -1)
        angle_residual_normalized = angle_residual_normalized.reshape(
            num_layers, batch, num_queries, -1
        )
        # each bin covers 2*pi/num_angle_bin, so a residual of 1 spans one bin
        angle_residual = angle_residual_normalized * (
            np.pi / angle_residual_normalized.shape[-1]
        )

        outputs = []
        for l in range(num_layers):
            (
                center_normalized,
                center_unnormalized,
            ) = self.box_processor.compute_predicted_center(
                center_offset[l], query_xyz, point_cloud_dims
            )
            angle_continuous = self.box_processor.compute_predicted_angle(
                angle_logits[l], angle_residual[l]
            )
            size_unnormalized = self.box_processor.compute_predicted_size(
                size_normalized[l], point_cloud_dims
            )
            box_corners = self.box_processor.box_parametrization_to_corners(
                center_unnormalized, size_unnormalized, angle_continuous
            )

            # only used for matching and evaluation, not for the loss
            with torch.no_grad():
                (
                    semcls_prob,
                    objectness_prob,
                ) = self.box_processor.compute_objectness_and_cls_prob(cls_logits[l])

            outputs.append(
                {
                    "sem_cls_logits": cls_logits[l],
                    "center_normalized": center_normalized.contiguous(),
                    "center_unnormalized": center_unnormalized,
                    "size_normalized": size_normalized[l],
                    "size_unnormalized": size_unnormalized,
                    "angle_logits": angle_logits[l],
                    "angle_residual": angle_residual[l],
                    "angle_residual_normalized": angle_residual_normalized[l],
                    "angle_continuous": angle_continuous,
                    "objectness_prob": objectness_prob,
                    "sem_cls_prob": semcls_prob,
                    "box_corners": box_corners,
                }
            )

        # intermediate decoder layers are only used during training
        aux_outputs = outputs[:-1]
        outputs = outputs[-1]

        return {"outputs": outputs, "aux_outputs": aux_outputs}

    def forward(
        self, inputs: dict[str, Float[Tensor, "..."]], encoder_only: bool = False
    ) -> Union[
        dict[str, Union[dict[str, Tensor], list[dict[str, Tensor]]]],
        tuple[Float[Tensor, "b n_out 3"], Float[Tensor, "b n_out c"]],
    ]:
        point_clouds = inputs["point_clouds"]

        enc_xyz, enc_features, enc_inds = self.run_encoder(point_clouds)
        enc_features = self.encoder_to_decoder_projection(
            enc_features.permute(1, 2, 0)
        ).permute(2, 0, 1)

        if encoder_only:
            return enc_xyz, enc_features.transpose(0, 1)

        point_cloud_dims = [
            inputs["point_cloud_dims_min"],
            inputs["point_cloud_dims_max"],
        ]
        query_xyz, query_embed = self.get_query_embeddings(enc_xyz, point_cloud_dims)

        enc_pos = self.pos_embedding(enc_xyz, input_range=point_cloud_dims)
        enc_pos = enc_pos.permute(2, 0, 1)
        query_embed = query_embed.permute(2, 0, 1)
        tgt = torch.zeros_like(query_embed)

        box_features = self.decoder(
            tgt, enc_features, query_pos=query_embed, pos=enc_pos
        )[0]

        return self.get_box_predictions(query_xyz, point_cloud_dims, box_features)


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def build_preencoder(args: Any) -> nn.Module:
    """Where: stage one. Turns N raw points into npoints described centres.

    Radius 0.2 and nsample 64 are in whatever units the point cloud
    carries, so this builder assumes a unit cube, which is what the training
    setup feeds it.
    """
    # use_color adds RGB channels, and use_xyz adds the 3 coordinates inside
    # the set-abstraction module
    mlp_dims = [3 * int(args.use_color), 64, 128, args.enc_dim]
    return PointnetSAModuleVotes(
        radius=0.2,
        nsample=64,
        npoint=args.preenc_npoints,
        mlp=mlp_dims,
        normalize_xyz=True,
    )


def build_encoder(args: Any) -> nn.Module:
    """Where: stage two. Self-attention over the pre-encoder's centres.

    enc_type picks between two shapes:

    - "vanilla": a plain TransformerEncoder of enc_nlayers layers, every
      point attending to every other.
    - "masked": 3DETR-m's encoder, a fixed three layers. Layer 1 runs on all
      2048 points with attention masked inside 0.16 m, then
      interim_downsampling halves the cloud to 1024 with a set abstraction at
      0.4 m, then layers 2 and 3 run with masks at 0.64 m and 1.44 m. Those
      are the thresholds in force, not the paper's 0.4, 0.8 and 1.2; see the
      note on masking_radius below. The masking is a local inductive bias,
      and upstream measures it as worth about 9.5 AP50 on ScanNetV2.
    """
    if args.enc_type == "vanilla":
        encoder_layer = TransformerEncoderLayer(
            d_model=args.enc_dim,
            nhead=args.enc_nhead,
            dim_feedforward=args.enc_ffn_dim,
            dropout=args.enc_dropout,
            activation=args.enc_activation,
        )
        return TransformerEncoder(
            encoder_layer=encoder_layer, num_layers=args.enc_nlayers
        )
    elif args.enc_type == "masked":
        encoder_layer = TransformerEncoderLayer(
            d_model=args.enc_dim,
            nhead=args.enc_nhead,
            dim_feedforward=args.enc_ffn_dim,
            dropout=args.enc_dropout,
            activation=args.enc_activation,
        )
        interim_downsampling = PointnetSAModuleVotes(
            radius=0.4,
            nsample=32,
            npoint=args.preenc_npoints // 2,
            mlp=[args.enc_dim, 256, 256, args.enc_dim],
            normalize_xyz=True,
        )
        # Radii as the paper names them are 0.4, 0.8 and 1.2 metres, but they
        # are squared here while MaskedTransformerEncoder.compute_mask compares
        # them against torch.cdist distances, which are not squared. Upstream
        # does the same, so this reproduces the effective thresholds 0.16, 0.64
        # and 1.44 rather than the documented ones.
        masking_radius = [math.pow(x, 2) for x in [0.4, 0.8, 1.2]]
        return MaskedTransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=3,
            interim_downsampling=interim_downsampling,
            masking_radius=masking_radius,
        )
    raise ValueError(f"Unknown encoder type {args.enc_type}")


def build_decoder(args: Any) -> nn.Module:
    """Where: stage three. Cross-attention from queries to encoder features.

    return_intermediate=True because the loss supervises every layer, which
    is why head outputs carry a leading layer dimension.
    """
    decoder_layer = TransformerDecoderLayer(
        d_model=args.dec_dim,
        nhead=args.dec_nhead,
        dim_feedforward=args.dec_ffn_dim,
        dropout=args.dec_dropout,
    )
    return TransformerDecoder(
        decoder_layer, num_layers=args.dec_nlayers, return_intermediate=True
    )


def build_3detr(
    args: Any, dataset_config: DatasetConfig
) -> tuple[Model3DETR, BoxProcessor]:
    """Assemble the three stages into one Model3DETR.

    args only needs to carry the attribute names read by the three builders
    above, so an argparse.Namespace, a dataclass or a SimpleNamespace
    all work.
    """
    pre_encoder = build_preencoder(args)
    encoder = build_encoder(args)
    decoder = build_decoder(args)
    model = Model3DETR(
        pre_encoder,
        encoder,
        decoder,
        dataset_config,
        encoder_dim=args.enc_dim,
        decoder_dim=args.dec_dim,
        mlp_dropout=args.mlp_dropout,
        num_queries=args.nqueries,
    )
    output_processor = BoxProcessor(dataset_config)
    return model, output_processor
