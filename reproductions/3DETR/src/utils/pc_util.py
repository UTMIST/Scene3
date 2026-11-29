"""Point-cloud tensor helpers.

Ported from facebookresearch/3DETR (Apache-2.0), utils/pc_util.py at commit
a5d1aadfdde245d68fc1bde9e67a1d344d4ecc47. Only the two helpers used by the 3DETR
model path are included; the IO and visualisation helpers are not.

Contents
--------
- shift_scale_points: rescale points from a source range onto a destination
  range, applied identically to every scene in the batch.
- scale_points: multiply points by a per-scene factor.

PointCloud and PointRange are the type aliases for what these accept: either
(b, n, d) or (b, c, n, d) points, and a [min, max] pair of (b, d) tensors. The
range arrives either stacked as one (2, b, d) tensor, which is what
Model3DETR.point_cloud_dims produces, or as a list of two (b, d) tensors, which
is what hand-written callers pass.

Note the default destination range is [0, 1], not [-1, 1]. The positional
encoding multiplies by 2 * pi afterwards, so the network sees angles in
[0, 2 * pi].
"""

from collections.abc import Sequence
from typing import Optional, Union

import torch
from jaxtyping import Float
from torch import Tensor

# Points are either (b, n, d) or, with a channel axis, (b, c, n, d).
PointCloud = Union[Float[Tensor, "b n d"], Float[Tensor, "b c n d"]]
# [min, max] of a batch, each corner (b, d): stacked as (2, b, d), or a pair.
PointRange = Union[Float[Tensor, "2 b d"], Sequence[Float[Tensor, "b d"]]]

__all__ = ["shift_scale_points", "scale_points"]


def shift_scale_points(
    pred_xyz: PointCloud,
    src_range: PointRange,
    dst_range: Optional[PointRange] = None,
) -> PointCloud:
    """Rescale points from src_range onto dst_range.

    Parameters
    ----------
    pred_xyz : torch.Tensor
        (B, N, D) or (B, C, N, D) points.
    src_range : sequence of two tensors
        [min, max], each (B, D).
    dst_range : sequence of two tensors, optional
        [min, max], each (B, D).  Defaults to [0, 1].

    Returns
    -------
    torch.Tensor
        Points of the same shape as pred_xyz.
    """
    if dst_range is None:
        dst_range = [
            torch.zeros((src_range[0].shape[0], 3), device=src_range[0].device),
            torch.ones((src_range[0].shape[0], 3), device=src_range[0].device),
        ]

    # A 4D input (B, C, N, D) needs the range broadcast along the channel axis.
    if pred_xyz.ndim == 4:
        src_range = [x[:, None] for x in src_range]
        dst_range = [x[:, None] for x in dst_range]

    assert src_range[0].shape[0] == pred_xyz.shape[0]
    assert dst_range[0].shape[0] == pred_xyz.shape[0]
    assert src_range[0].shape[-1] == pred_xyz.shape[-1]
    assert src_range[0].shape == src_range[1].shape
    assert dst_range[0].shape == dst_range[1].shape
    assert src_range[0].shape == dst_range[1].shape

    src_diff = src_range[1][:, None, :] - src_range[0][:, None, :]
    dst_diff = dst_range[1][:, None, :] - dst_range[0][:, None, :]
    prop_xyz = (
        ((pred_xyz - src_range[0][:, None, :]) * dst_diff) / src_diff
    ) + dst_range[0][:, None, :]
    return prop_xyz


def scale_points(pred_xyz: PointCloud, mult_factor: Float[Tensor, "b d"]) -> PointCloud:
    """Multiply (B, N, D) or (B, C, N, D) points by mult_factor (B, D)."""
    if pred_xyz.ndim == 4:
        mult_factor = mult_factor[:, None]
    scaled_xyz = pred_xyz * mult_factor[:, None, :]
    return scaled_xyz
