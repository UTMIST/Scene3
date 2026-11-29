"""Set abstraction: downsample a cloud and describe each new centre.

Adapted from facebookresearch/3DETR (Apache-2.0), file
third_party/pointnet2/pointnet2_modules.py at commit a5d1aad, which derives from
erikwijmans/Pointnet2_PyTorch.

Contents
--------
- PointnetSAModuleVotes: one set-abstraction block. Chooses centres, groups a
  neighbourhood around each, runs a shared MLP on every neighbour, and reduces
  each neighbourhood to one vector. It also returns the centre coordinates and
  indices, which is what "Votes" refers to and what lets a box be traced back to
  points.

The other upstream classes (PointnetSAModuleMSG, PointnetSAModule,
PointnetSAModuleMSGVotes, PointnetFPModule, PointnetLFPModuleMSG) belong to the
VoteNet baselines and can be added later against this interface.

Where this sits: stage one of the model, right after ops.py. It reads a dense
cloud and writes a shorter, richer one. Run once.

    8192 points in                 (B, 8192, 3)
    -> farthest-point sampling     choose 2048 spread-out centres
    -> ball query, radius 0.2      up to 64 neighbours per centre
    -> neighbour xyz - centre      local offsets, divided by the radius when
                                   normalize_xyz is set, so the same chair leg
                                   reads the same at x=5 and at x=-2
    -> shared MLP 9 -> 64 -> 128 -> 256
    -> max over the 64 neighbours  one 256-number summary per centre
    =                              (B, 256, 2048) plus the 2048 indices

Max rather than mean is what makes the summary insensitive to point order and to
how densely one wall happened to be scanned.
"""

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor

from src.model import ops
from src.model.layers import SharedMLP

__all__ = ["PointnetSAModuleVotes"]

# Three values normally, four when ret_unique_cnt is on: the extra one is the
# number of distinct points inside each ball.
SAModuleReturn = Union[
    tuple[
        Float[Tensor, "b npoint 3"],
        Float[Tensor, "b c_out npoint"],
        Int[Tensor, "b npoint"],
    ],
    tuple[
        Float[Tensor, "b npoint 3"],
        Float[Tensor, "b c_out npoint"],
        Optional[Int[Tensor, "b npoint"]],
        Int[Tensor, "b npoint"],
    ],
]


class PointnetSAModuleVotes(nn.Module):
    """Set abstraction that also returns the sampled centre indices.

    Where: stage one, run once. The 2048 centre indices it returns are
    what the decoder's queries are chosen from, so a box prediction can always be
    traced back to a real point in the scan.

    The name is jargon for a simple idea: take a group of points that are near each
    other, describe the group as one vector, keep the location. Repeat that and a
    million points become a few thousand descriptions, each of which still knows
    where it is.

    Parameters: mlp (channel list, excluding the 3 coordinates concatenated on when
    use_xyz), npoint (centres to sample), radius
    and nsample (ball query), normalize_xyz (divide the local offsets by radius, so
    local geometry does not depend on distance from the sensor; 3DETR sets this),
    sample_uniformly (draw neighbours at random from the ball).
    """

    def __init__(
        self,
        *,
        mlp: list[int],
        npoint: int,
        radius: Optional[float] = None,
        nsample: Optional[int] = None,
        bn: bool = True,
        use_xyz: bool = True,
        pooling: str = "max",
        sigma: Optional[float] = None,
        normalize_xyz: bool = False,
        sample_uniformly: bool = False,
        ret_unique_cnt: bool = False,
    ) -> None:
        super().__init__()
        if radius is None or nsample is None:
            raise ValueError("radius and nsample are required")
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.pooling = pooling
        self.mlp_module: nn.Module
        self.use_xyz = use_xyz
        self.sigma = sigma if sigma is not None else radius / 2
        self.normalize_xyz = normalize_xyz
        self.ret_unique_cnt = ret_unique_cnt

        self.grouper: nn.Module
        self.grouper = ops.QueryAndGroup(
            radius,
            nsample,
            use_xyz=use_xyz,
            ret_grouped_xyz=True,
            normalize_xyz=normalize_xyz,
            sample_uniformly=sample_uniformly,
            ret_unique_cnt=ret_unique_cnt,
        )

        # copy before mutating: upstream does `mlp_spec = mlp` and adds 3 to
        # the caller's list in place, which compounds if the list is reused
        mlp_spec = list(mlp)
        if use_xyz and len(mlp_spec) > 0:
            mlp_spec[0] += 3
        self.mlp_module = SharedMLP(mlp_spec, bn=bn)

    def forward(
        self,
        xyz: Float[Tensor, "b n 3"],
        features: Optional[Float[Tensor, "b c_in n"]] = None,
        inds: Optional[Int[Tensor, "b npoint"]] = None,
    ) -> SAModuleReturn:
        """Apply one set-abstraction step.

        Parameters
        ----------
        xyz : torch.Tensor
            (B, N, 3) point coordinates.
        features : torch.Tensor, optional
            (B, C, N) per-point features.  Note the different axis order
            from xyz.
        inds : torch.Tensor, optional
            (B, npoint) precomputed centre indices, skipping the farthest
            point sampling.

        Returns
        -------
        tuple
            (new_xyz (B, npoint, 3), new_features (B, mlp[-1], npoint),
            inds (B, npoint)), plus unique_cnt when ret_unique_cnt.
        """
        xyz_flipped = xyz.transpose(1, 2).contiguous()
        if inds is None:
            inds = ops.furthest_point_sample(xyz, self.npoint)
        else:
            assert inds.shape[1] == self.npoint
        # gather operates on (B, C, N), hence the flip back and forth
        new_xyz = ops.gather_operation(xyz_flipped, inds).transpose(1, 2).contiguous()

        if not self.ret_unique_cnt:
            grouped_features, grouped_xyz = self.grouper(xyz, new_xyz, features)
        else:
            grouped_features, grouped_xyz, unique_cnt = self.grouper(
                xyz, new_xyz, features
            )

        new_features = self.mlp_module(
            grouped_features
        )  # (B, mlp[-1], npoint, nsample)

        if self.pooling == "max":
            new_features = F.max_pool2d(
                new_features, kernel_size=[1, new_features.size(3)]
            )
        elif self.pooling == "avg":
            new_features = F.avg_pool2d(
                new_features, kernel_size=[1, new_features.size(3)]
            )
        elif self.pooling == "rbf":
            # radial basis kernel weighting, normalised by nsample
            rbf = torch.exp(
                -1 * grouped_xyz.pow(2).sum(1, keepdim=False) / (self.sigma**2) / 2
            )  # (B, npoint, nsample)
            new_features = torch.sum(
                new_features * rbf.unsqueeze(1), -1, keepdim=True
            ) / float(self.nsample)
        else:
            raise ValueError(f"Unknown pooling {self.pooling}")

        new_features = new_features.squeeze(-1)  # (B, mlp[-1], npoint)

        if not self.ret_unique_cnt:
            return new_xyz, new_features, inds
        return new_xyz, new_features, inds, unique_cnt
