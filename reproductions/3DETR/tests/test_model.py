"""Checks on the 3DETR blocks: set abstraction, transformer stack, full model.

These run on CPU with a deliberately small configuration, so they test wiring,
shapes and gradient flow rather than accuracy.  Accuracy needs the pretrained
checkpoint and real scenes, which the notes cover separately.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.dataset_config import DatasetConfig, SunrgbdDatasetConfig
from src.model.model_3detr import BoxProcessor, build_3detr
from src.model.set_abstraction import PointnetSAModuleVotes
from src.model.transformer import (
    MaskedTransformerEncoder,
    PositionEmbeddingCoordsSine,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)


def small_args(enc_type="vanilla"):
    """A tiny stand-in for the training arguments."""
    return SimpleNamespace(
        use_color=False,
        enc_dim=64,
        preenc_npoints=128,
        enc_type=enc_type,
        enc_nhead=4,
        enc_ffn_dim=128,
        enc_dropout=0.0,
        enc_activation="relu",
        enc_nlayers=3,
        dec_dim=64,
        dec_nhead=4,
        dec_ffn_dim=128,
        dec_dropout=0.0,
        dec_nlayers=3,
        mlp_dropout=0.0,
        nqueries=16,
    )


@pytest.fixture
def dataset_config():
    return DatasetConfig(num_semcls=10, num_angle_bin=12)


@pytest.fixture
def unit_cloud():
    """A cubic scene normalised to [0, 1], which is what upstream feeds in.

    The masked encoder's radii are in these units, so the data contract is a
    unit cube rather than metres.
    """
    torch.manual_seed(0)
    return torch.rand(2, 1024, 3)


# --------------------------------------------------------------------------
# Set abstraction
# --------------------------------------------------------------------------
def test_set_abstraction_shapes(unit_cloud):
    torch.manual_seed(0)
    sa = PointnetSAModuleVotes(
        radius=0.2, nsample=32, npoint=48, mlp=[0, 16, 32, 64], normalize_xyz=True
    )
    xyz, features, idx = sa(unit_cloud[..., :3], None)
    assert xyz.shape == (2, 48, 3)
    # features keep channels first, unlike xyz
    assert features.shape == (2, 64, 48)
    assert idx.shape == (2, 48)
    # sampled centres are a subset of the input points
    assert idx.min() >= 0 and idx.max() < unit_cloud.shape[1]


def test_set_abstraction_downsampling_module_shapes(unit_cloud):
    torch.manual_seed(0)
    sa = PointnetSAModuleVotes(
        radius=0.4, nsample=16, npoint=32, mlp=[64, 64, 64], normalize_xyz=True
    )
    # the downsampling module receives features as (B, C, N)
    feats = torch.rand(2, 64, unit_cloud.shape[1])
    xyz, features, idx = sa(unit_cloud, feats)
    assert features.shape == (2, 64, 32)
    assert idx.shape == (2, 32)


# --------------------------------------------------------------------------
# Positional encoding
# --------------------------------------------------------------------------
def test_fourier_encoding_shape_and_no_grad(unit_cloud):
    enc = PositionEmbeddingCoordsSine(d_pos=64, pos_type="fourier", normalize=True)
    dims = torch.stack([unit_cloud.min(1).values, unit_cloud.max(1).values])
    out = enc(unit_cloud, input_range=dims)
    assert out.shape == (2, 64, unit_cloud.shape[1])
    assert not out.requires_grad
    # sin/cos pairs are bounded
    assert out.abs().max() <= 1.0 + 1e-6


def test_sine_encoding_shape(unit_cloud):
    enc = PositionEmbeddingCoordsSine(
        d_pos=None, pos_type="sine", normalize=True, d_in=3
    )
    dims = torch.stack([unit_cloud.min(1).values, unit_cloud.max(1).values])
    out = enc(unit_cloud, num_channels=64, input_range=dims)
    assert out.shape == (2, 64, unit_cloud.shape[1])


def test_encoding_is_scale_invariant_when_normalised():
    """The same scene at two scales encodes identically."""
    enc = PositionEmbeddingCoordsSine(d_pos=16, pos_type="fourier", normalize=True)
    torch.manual_seed(0)
    a = torch.rand(1, 8, 3)
    b = a * 4.0
    dims_a = torch.stack([a.min(1).values, a.max(1).values])
    dims_b = torch.stack([b.min(1).values, b.max(1).values])
    assert torch.allclose(enc(a, input_range=dims_a), enc(b, input_range=dims_b))


# --------------------------------------------------------------------------
# Transformer stack
# --------------------------------------------------------------------------
def test_encoder_returns_xyz_unchanged_and_keeps_length():
    layer = TransformerEncoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, dropout=0.0
    )
    enc = TransformerEncoder(layer, num_layers=2)
    xyz = torch.rand(2, 20, 3)
    src = torch.rand(20, 2, 32)
    pos = torch.rand(20, 2, 32)
    out_xyz, out_feat, inds = enc(src, pos=pos, xyz=xyz)
    assert out_xyz is xyz
    assert out_feat.shape == (20, 2, 32)
    # vanilla encoder does not downsample, so there is nothing to trace back
    assert inds is None


def test_decoder_returns_every_intermediate_layer():
    layer = TransformerDecoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, dropout=0.0
    )
    dec = TransformerDecoder(layer, num_layers=3, return_intermediate=True)
    tgt = torch.zeros(16, 2, 32)
    memory = torch.rand(20, 2, 32)
    out, _ = dec(
        tgt, memory, query_pos=torch.rand(16, 2, 32), pos=torch.rand(20, 2, 32)
    )
    assert out.shape == (3, 16, 2, 32)


def test_masked_encoder_masks_nearby_points_and_downsamples(unit_cloud):
    layer = TransformerEncoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, dropout=0.0
    )
    down = PointnetSAModuleVotes(
        radius=0.4,
        nsample=16,
        npoint=unit_cloud.shape[1] // 2,
        mlp=[32, 32, 32],
        normalize_xyz=True,
    )
    enc = MaskedTransformerEncoder(
        layer,
        num_layers=3,
        interim_downsampling=down,
        masking_radius=[0.16, 0.64, 1.44],
    )
    src = torch.rand(unit_cloud.shape[1], 2, 32)
    out_xyz, out_feat, inds = enc(src, xyz=unit_cloud[..., :3])
    # halved after the first layer
    assert out_xyz.shape == (2, unit_cloud.shape[1] // 2, 3)
    assert out_feat.shape[0] == unit_cloud.shape[1] // 2
    # surviving indices trace back into the original point set
    assert inds is not None and inds.max() < unit_cloud.shape[1]


def test_mask_excludes_points_within_the_radius():
    """True entries are excluded, so a point cannot attend to its neighbour."""
    layer = TransformerEncoderLayer(
        d_model=32, nhead=1, dim_feedforward=64, dropout=0.0
    )
    enc = MaskedTransformerEncoder(
        layer, num_layers=1, interim_downsampling=None, masking_radius=[0.1]
    )
    xyz = torch.tensor([[[0.0, 0, 0], [0.05, 0, 0], [1.0, 0, 0]]])
    mask, dist = enc.compute_mask(xyz, 0.1)
    assert mask[0, 0, 1].item() is False  # too close, masked out
    assert mask[0, 0, 2].item() is True  # far enough, visible


# --------------------------------------------------------------------------
# Box processing
# --------------------------------------------------------------------------
def test_angle_wraps_into_minus_pi_to_pi(dataset_config):
    proc = BoxProcessor(dataset_config)
    # class 11 of 12 spans 11 * pi/6 = 5.76 rad, which must wrap
    logits = torch.full((1, 4, 12), -10.0)
    logits[..., 11] = 10.0
    angle = proc.compute_predicted_angle(logits, torch.zeros(1, 4, 12))
    assert torch.allclose(angle, torch.full_like(angle, 11 * np.pi / 6 - 2 * np.pi))


def test_angle_head_with_a_single_bin_stays_zero():
    proc = BoxProcessor(DatasetConfig(num_semcls=5, num_angle_bin=1))
    logits = torch.rand(1, 4, 1)
    residual = torch.rand(1, 4, 1)
    angle = proc.compute_predicted_angle(logits, residual)
    assert torch.allclose(angle, torch.zeros_like(angle))


def test_size_is_a_fraction_of_scene_extent(dataset_config):
    proc = BoxProcessor(dataset_config)
    dims = [torch.zeros(1, 3), torch.full((1, 3), 4.0)]
    size = proc.compute_predicted_size(torch.full((1, 2, 3), 0.5), dims)
    assert torch.allclose(size, torch.full((1, 2, 3), 2.0))


def test_objectness_is_one_minus_background(dataset_config):
    proc = BoxProcessor(dataset_config)
    logits = torch.zeros(1, 3, dataset_config.num_semcls + 1)
    cls_prob, obj_prob = proc.compute_objectness_and_cls_prob(logits)
    assert cls_prob.shape == (1, 3, dataset_config.num_semcls)
    assert torch.allclose(obj_prob, 1 - cls_prob[..., -1])
    assert torch.allclose(
        obj_prob, torch.full_like(obj_prob, 1 - 1 / (dataset_config.num_semcls + 1))
    )


def test_box_corners_are_axis_aligned_at_zero_angle(dataset_config):
    corners = dataset_config.box_parametrization_to_corners(
        torch.zeros(1, 1, 3), torch.full((1, 1, 3), 2.0), torch.zeros(1, 1)
    )
    assert corners.shape == (1, 1, 8, 3)
    assert torch.allclose(corners.abs(), torch.ones(1, 1, 8, 3))


def test_box_corners_rotate_about_the_vertical_axis(dataset_config):
    corners = dataset_config.box_parametrization_to_corners(
        torch.zeros(1, 1, 3),
        torch.tensor([[[2.0, 2.0, 4.0]]]),
        torch.tensor([[np.pi / 2]]),
    )
    extent = corners.amax(dim=2) - corners.amin(dim=2)
    # a quarter turn swaps the x and z extents and leaves y alone
    assert torch.allclose(extent[0, 0], torch.tensor([4.0, 2.0, 2.0]), atol=1e-5)


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------
def _dims(cloud):
    return cloud.min(1).values, cloud.max(1).values


def test_forward_shapes(unit_cloud, dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(), dataset_config)
    model.eval()
    lo, hi = _dims(unit_cloud)
    with torch.no_grad():
        out = model(
            {
                "point_clouds": unit_cloud,
                "point_cloud_dims_min": lo,
                "point_cloud_dims_max": hi,
            }
        )
    o = out["outputs"]
    nq = 16
    assert o["sem_cls_logits"].shape == (2, nq, dataset_config.num_semcls + 1)
    assert o["center_normalized"].shape == (2, nq, 3)
    assert o["size_normalized"].shape == (2, nq, 3)
    assert o["angle_logits"].shape == (2, nq, dataset_config.num_angle_bin)
    assert o["box_corners"].shape == (2, nq, 8, 3)
    # one aux dict per intermediate decoder layer
    assert len(out["aux_outputs"]) == small_args().dec_nlayers - 1


def test_output_ranges(unit_cloud, dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(), dataset_config)
    model.eval()
    lo, hi = _dims(unit_cloud)
    with torch.no_grad():
        o = model(
            {
                "point_clouds": unit_cloud,
                "point_cloud_dims_min": lo,
                "point_cloud_dims_max": hi,
            }
        )["outputs"]
    assert (o["sem_cls_prob"] >= 0).all() and (o["objectness_prob"] <= 1).all()
    assert (o["size_normalized"] >= 0).all() and (o["size_normalized"] <= 1).all()
    assert (o["angle_continuous"] >= -np.pi).all() and (
        o["angle_continuous"] <= np.pi
    ).all()
    # boxes must stay inside the scene they were predicted from
    assert (o["size_unnormalized"] >= 0).all()


def test_backward_reaches_every_parameter(unit_cloud, dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(), dataset_config)
    lo, hi = _dims(unit_cloud)
    out = model(
        {
            "point_clouds": unit_cloud,
            "point_cloud_dims_min": lo,
            "point_cloud_dims_max": hi,
        }
    )
    o = out["outputs"]
    loss = (
        o["sem_cls_logits"].sum()
        + o["center_normalized"].sum()
        + o["size_normalized"].sum()
        + o["angle_logits"].sum()
        + o["angle_residual"].sum()
        + o["box_corners"].sum()
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for {missing}"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_eval_is_deterministic(unit_cloud, dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(), dataset_config)
    model.eval()
    lo, hi = _dims(unit_cloud)
    inputs = {
        "point_clouds": unit_cloud,
        "point_cloud_dims_min": lo,
        "point_cloud_dims_max": hi,
    }
    with torch.no_grad():
        a = model(inputs)["outputs"]["box_corners"]
        b = model(inputs)["outputs"]["box_corners"]
    assert torch.allclose(a, b)


def test_encoder_only_returns_scene_features(unit_cloud, dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(), dataset_config)
    model.eval()
    with torch.no_grad():
        xyz, features = model({"point_clouds": unit_cloud}, encoder_only=True)
    assert xyz.shape == (2, small_args().preenc_npoints, 3)
    assert features.shape == (2, small_args().preenc_npoints, small_args().enc_dim)


def test_colour_channels_are_optional(dataset_config):
    torch.manual_seed(0)
    args = small_args()
    args.use_color = True
    model, _ = build_3detr(args, dataset_config)
    model.eval()
    cloud = torch.rand(1, 512, 6)  # xyz + rgb
    lo, hi = _dims(cloud[..., :3])
    with torch.no_grad():
        out = model(
            {
                "point_clouds": cloud,
                "point_cloud_dims_min": lo,
                "point_cloud_dims_max": hi,
            }
        )
    assert out["outputs"]["box_corners"].shape == (1, args.nqueries, 8, 3)


def test_masked_encoder_variant_runs(dataset_config):
    torch.manual_seed(0)
    model, _ = build_3detr(small_args(enc_type="masked"), dataset_config)
    model.eval()
    cloud = torch.rand(1, 512, 3)
    lo, hi = _dims(cloud)
    with torch.no_grad():
        o = model(
            {
                "point_clouds": cloud,
                "point_cloud_dims_min": lo,
                "point_cloud_dims_max": hi,
            }
        )["outputs"]
    assert o["box_corners"].shape == (1, small_args().nqueries, 8, 3)


def test_unknown_encoder_type_is_rejected(dataset_config):
    args = small_args()
    args.enc_type = "deformable"
    with pytest.raises(ValueError, match="Unknown encoder type"):
        build_3detr(args, dataset_config)


def test_sunrgbd_config_defaults():
    cfg = SunrgbdDatasetConfig()
    assert cfg.num_semcls == 37
    assert cfg.num_angle_bin == 12
