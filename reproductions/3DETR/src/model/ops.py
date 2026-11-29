"""PointNet++ style point operations in pure PyTorch.

Where this sits: between the raw scan and the transformer. Nothing here learns;
these operations only decide which points are looked at together. They are
plumbing, which is why they can be checked against hand-written loops.

    a scene as points            (B, 8192, 3)   x,y,z in metres
    -> furthest_point_sample     pick 2048 spread-out points
    -> ball_query                for each, find up to 64 neighbours nearby
    -> group_points              collect those neighbours into little clouds
    -> SharedMLP (layers.py)     one small network on every little cloud
    =                            (B, 256, 2048) 256 numbers per spot

Shapes are written ``(B, N, C)``: ``B`` scenes handled at once (a "batch"),
``N`` points per scene, and ``C`` numbers describing each point.

Upstream 3DETR builds these as CUDA extensions in
``third_party/pointnet2/pointnet2_utils.py``.  This module reimplements the
subset the 3DETR model path needs, in plain PyTorch, so nothing has to be
compiled.  The API and tensor conventions match upstream: coordinates are
``(B, N, 3)`` while feature maps are ``(B, C, N)``.

Everything here is differentiable with respect to values (features and
coordinates); indices carry no gradient, so the backward pass of the sampling
functions returns ``None``.
"""

import torch
import torch.nn as nn

__all__ = [
    "furthest_point_sample",
    "ball_query",
    "group_points",
    "gather_operation",
    "QueryAndGroup",
]


# --------------------------------------------------------------------------
# Index-producing operations
# --------------------------------------------------------------------------
def furthest_point_sample(xyz, npoint):
    """Repeatedly sample the furthest point from an existing set of points.

    Where: the first step of the pre-encoder, before anything is learned. It
    decides which points survive, so later stages see the whole room instead of
    a dense cluster in one corner.

    Start at one point, then repeatedly add whichever point is farthest from
    everything picked so far. On a room scan that picks the far corners and the
    table ends before it picks more points along a flat wall, which is how a
    fixed budget of points stays spread out.

    Example: three points at 0, 0.5 and 0.2 on a line, three wanted, come back
    as ``[0, 2, 1]``. Start at 0, 0.5 is farthest, then 0.2 is farthest from
    both of those.

    Parameters
    ----------
    xyz : torch.Tensor
        ``(B, N, 3)`` coordinates.
    npoint : int
        Number of points to keep.  Clamped to ``N``.

    Returns
    -------
    torch.Tensor
        ``(B, npoint)`` int32 indices, matching upstream's dtype.
    """
    B, N, _ = xyz.shape
    npoint = min(int(npoint), N)
    device = xyz.device
    idx = torch.zeros((B, npoint), dtype=torch.long, device=device)
    # min distance from each point to the already selected set
    min_dist = torch.full((B, N), float("inf"), device=device, dtype=xyz.dtype)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch = torch.arange(B, device=device)
    for i in range(npoint):
        idx[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)  # (B, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(-1)  # (B, N)
        min_dist = torch.minimum(min_dist, dist)
        farthest = min_dist.max(-1).indices
    return idx.to(torch.int32)


def ball_query(radius, nsample, xyz, new_xyz, sample_uniformly=False):
    """All neighbours within ``radius`` of each query point.

    Where: the second step of the pre-encoder. A point's neighbourhood is its
    local context: what is that patch of surface attached to.

    Example: for a centre at the middle of a tabletop with ``radius=0.2`` and
    ``nsample=64``, this returns the indices of up to 64 points within 20 cm,
    nearest first. If only 30 points are that close, the nearest is repeated to
    fill the 64 slots, so the output shape never depends on how dense the scan
    is. If nothing is that close, every slot is 0.

    Parameters
    ----------
    radius : float
    nsample : int
        Maximum number of neighbours returned per query.
    xyz : torch.Tensor
        ``(B, N, 3)`` points to search.
    new_xyz : torch.Tensor
        ``(B, S, 3)`` query centres.
    sample_uniformly : bool
        When ``True`` the ``nsample`` neighbours are drawn uniformly at random
        from the ball instead of taking the first ones in index order.

    Returns
    -------
    torch.Tensor
        ``(B, S, nsample)`` int32 indices.  Queries with fewer than ``nsample``
        neighbours are padded by repeating the first neighbour, and empty balls
        are padded with index 0 (upstream behaviour).
    """
    dists = torch.cdist(new_xyz, xyz)  # (B, S, N)
    in_ball = dists < radius
    B, S, N = in_ball.shape
    device = xyz.device

    # The CUDA kernel collects in-ball neighbours into a buffer in ascending
    # distance order (insertion_sort), so ordering by distance -- not by index
    # -- is what reproduces upstream behaviour.  Points inside a ball are a
    # prefix of the distance-sorted order.
    if sample_uniformly:
        key = torch.rand((B, S, N), device=device)
    else:
        key = dists

    # stable sort keeps ties in index order, which keeps this deterministic
    perm = torch.argsort(key, dim=-1, stable=True)[..., : min(nsample, N)]
    valid = torch.gather(in_ball, -1, perm)  # (B, S, <=nsample)

    if perm.shape[-1] < nsample:
        # upstream always returns nsample slots, even with fewer points than that
        extra = nsample - perm.shape[-1]
        perm = torch.cat(
            [perm, torch.zeros((B, S, extra), dtype=perm.dtype, device=device)], -1
        )
        valid = torch.cat(
            [valid, torch.zeros((B, S, extra), dtype=torch.bool, device=device)], -1
        )

    if valid.all():
        return perm.to(torch.int32)

    # padding: repeat the closest neighbour, or 0 when the ball was empty
    has_any = valid.any(-1, keepdim=True)
    first = torch.where(has_any, perm[..., :1], torch.zeros_like(perm[..., :1]))
    first = first.expand_as(perm)
    perm = torch.where(valid, perm, first)
    return perm.to(torch.int32)


# --------------------------------------------------------------------------
# Gather / group
# --------------------------------------------------------------------------
def gather_operation(features, idx):
    """Gather along the point axis.

    Where: the plumbing between ``ball_query`` and the shared network. Out of
    the descriptions of all 8192 points it keeps only the 64 that belong to one
    centre.

    Example: ``features`` ``(B, 256, 8192)`` with ``idx`` ``(B, 2048, 64)``
    gives ``(B, 256, 131072)``, the 64 neighbours of each of the 2048 centres,
    one after another.

    Parameters
    ----------
    features : torch.Tensor
        ``(B, C, N)``.
    idx : torch.Tensor
        ``(B, S)`` indices into ``N``.

    Returns
    -------
    torch.Tensor
        ``(B, C, S)``.
    """
    B, C, N = features.shape
    S = idx.shape[1]
    idx = idx.long().unsqueeze(1).expand(B, C, S)
    return torch.gather(features, 2, idx)


def group_points(points, idx):
    """Gather neighbourhood vectors.

    Where: same data as ``gather_operation``, laid out differently. That one
    flattens the neighbours into one long axis; this one keeps a slot per
    neighbour, which is the layout a per-neighbour network needs.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, C, N)``.
    idx : torch.Tensor
        ``(B, S, K)`` neighbour indices.

    Returns
    -------
    torch.Tensor
        ``(B, C, S, K)``.
    """
    B, C, N = points.shape
    S, K = idx.shape[1], idx.shape[2]
    flat = idx.long().reshape(B, 1, S * K).expand(B, C, S * K)
    out = torch.gather(points, 2, flat)
    return out.reshape(B, C, S, K)


# --------------------------------------------------------------------------
# Grouping modules
# --------------------------------------------------------------------------
class QueryAndGroup(nn.Module):
    """Group points around query centres and stack coordinates onto features.

    Where: inside ``PointnetSAModuleVotes``, as the step that actually builds the
    little clouds. A "group" is one centre plus its neighbours.

    Constructed by ``PointnetSAModuleVotes`` as
    ``QueryAndGroup(radius, nsample, use_xyz=..., ret_grouped_xyz=True,
    normalize_xyz=..., sample_uniformly=..., ret_unique_cnt=...)``.

    ``forward(xyz, new_xyz, features)`` returns, depending on the flags:

    - ``ret_unique_cnt``: ``(grouped_features, grouped_xyz, unique_cnt)``
    - ``ret_grouped_xyz``: ``(grouped_features, grouped_xyz)``
    - otherwise: ``grouped_features``

    with ``grouped_features`` of shape ``(B, C + 3, S, K)`` when ``use_xyz``.
    """

    def __init__(
        self,
        radius,
        nsample,
        use_xyz=True,
        ret_grouped_xyz=False,
        normalize_xyz=False,
        sample_uniformly=False,
        ret_unique_cnt=False,
    ):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz
        self.ret_grouped_xyz = ret_grouped_xyz
        self.normalize_xyz = normalize_xyz
        self.sample_uniformly = sample_uniformly
        self.ret_unique_cnt = ret_unique_cnt

    def forward(self, xyz, new_xyz, features=None):
        if features is not None and features.ndim != 3:
            raise ValueError(f"features must be (B, C, N), got {tuple(features.shape)}")
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"xyz must be (B, N, 3), got {tuple(xyz.shape)}")

        grouping = ball_query(
            self.radius,
            self.nsample,
            xyz,
            new_xyz,
            sample_uniformly=self.sample_uniformly,
        )  # (B, S, K)

        grouped_xyz = group_points(
            xyz.transpose(1, 2).contiguous(), grouping
        )  # (B, 3, S, K)
        if self.normalize_xyz:
            # make local geometry scale invariant: offsets from the centre,
            # in units of the radius
            grouped_xyz = grouped_xyz - new_xyz.transpose(1, 2).unsqueeze(-1)
            grouped_xyz = grouped_xyz / self.radius

        if features is not None:
            grouped_features = group_points(features, grouping)  # (B, C, S, K)
            if self.use_xyz:
                grouped_features = torch.cat([grouped_xyz, grouped_features], dim=1)
        else:
            # no colour/normal channels: the coordinates are the features
            grouped_features = grouped_xyz

        if self.ret_unique_cnt:
            dists = torch.cdist(new_xyz, xyz)
            unique_cnt = (dists < self.radius).sum(-1)
            return grouped_features, grouped_xyz, unique_cnt.to(torch.int32)
        if self.ret_grouped_xyz:
            return grouped_features, grouped_xyz
        return grouped_features
