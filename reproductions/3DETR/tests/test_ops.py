"""Checks on the point operations, against naive references.

Every op here replaces a CUDA kernel, so the test is not "does it run" but
"does it agree with the definition the kernel implements".  Where the kernel
has documented quirks -- ordering neighbours by distance, padding empty balls
with zero -- the quirk is what gets asserted.
"""

import torch

from src.model.ops import (
    QueryAndGroup,
    ball_query,
    furthest_point_sample,
    gather_operation,
    group_points,
)


# --------------------------------------------------------------------------
# Farthest point sampling
# --------------------------------------------------------------------------
def test_fps_greedy_on_a_line():
    """Starting from point 0, each new point is the farthest from those chosen."""
    xyz = torch.tensor(
        [[[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0], [10.0, 0, 0]]]
    )
    # from 0 the farthest is 10 (index 4); from {0, 10} it is 3 (index 3)
    idx = furthest_point_sample(xyz, 3)
    assert idx.tolist() == [[0, 4, 3]]


def test_fps_dtype_matches_upstream():
    xyz = torch.rand(2, 20, 3)
    assert furthest_point_sample(xyz, 5).dtype == torch.int32


def test_fps_never_repeats_and_respects_bounds():
    torch.manual_seed(0)
    xyz = torch.rand(3, 50, 3)
    idx = furthest_point_sample(xyz, 10)
    assert idx.shape == (3, 10)
    for b in range(3):
        assert idx[b].min() >= 0 and idx[b].max() < 50
        assert len(set(idx[b].tolist())) == 10


def test_fps_first_index_is_the_first_point():
    """Upstream seeds the kernel with point 0 of every batch element."""
    torch.manual_seed(1)
    xyz = torch.rand(4, 16, 3)
    assert furthest_point_sample(xyz, 3)[:, 0].tolist() == [0, 0, 0, 0]


def test_fps_clamps_to_the_number_of_points():
    xyz = torch.rand(1, 6, 3)
    idx = furthest_point_sample(xyz, 20)
    assert idx.shape == (1, 6)
    assert sorted(idx[0].tolist()) == list(range(6))


# --------------------------------------------------------------------------
# ball query
# --------------------------------------------------------------------------
def test_ball_query_orders_by_distance_then_pads_with_closest():
    """Neighbours come out nearest first, and short balls repeat the nearest."""
    # points at x = 0.1, 0.5, 0.2, 0.9, 0.3; query at the origin
    xyz = torch.tensor(
        [[[0.1, 0, 0], [0.5, 0, 0], [0.2, 0, 0], [0.9, 0, 0], [0.3, 0, 0]]]
    )
    new_xyz = torch.zeros(1, 1, 3)
    idx = ball_query(0.35, 4, xyz, new_xyz)
    # in ball: 0.1 (0), 0.2 (2), 0.3 (4); the 4th slot repeats the nearest
    assert idx.tolist() == [[[0, 2, 4, 0]]]


def test_ball_query_empty_ball_pads_with_zero():
    xyz = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0]]])
    new_xyz = torch.tensor([[[50.0, 0, 0]]])
    idx = ball_query(0.35, 3, xyz, new_xyz)
    assert idx.tolist() == [[[0, 0, 0]]]


def test_ball_query_matches_naive():
    torch.manual_seed(2)
    xyz = torch.rand(2, 40, 3)
    new_xyz = torch.rand(2, 7, 3)
    radius, nsample = 0.4, 5
    idx = ball_query(radius, nsample, xyz, new_xyz)
    assert idx.shape == (2, 7, nsample)

    for b in range(2):
        for s in range(7):
            d = torch.linalg.norm(xyz[b] - new_xyz[b, s], dim=-1)
            inside = torch.nonzero(d < radius).flatten()
            got = idx[b, s].tolist()
            if inside.numel() == 0:
                assert got == [0] * nsample
                continue
            # the closest point must be first, then ascending distances
            order = d[torch.tensor(got)]
            n_valid = min(inside.numel(), nsample)
            assert order[:n_valid].diff().min() >= 0
            assert got[0] == int(torch.argmin(d))
            # every real neighbour must be inside the ball
            assert all(float(d[g]) < radius for g in got[:n_valid])


def test_ball_query_is_not_differentiable():
    xyz = torch.rand(1, 10, 3, requires_grad=True)
    assert ball_query(0.5, 3, xyz, xyz[:, :2]).requires_grad is False


# --------------------------------------------------------------------------
# gather / group / interpolate
# --------------------------------------------------------------------------
def test_gather_operation_matches_indexing():
    torch.manual_seed(3)
    features = torch.rand(2, 4, 9)
    idx = torch.tensor([[0, 3, 8], [5, 1, 1]])
    out = gather_operation(features, idx)
    assert out.shape == (2, 4, 3)
    expected = torch.stack([features[0][:, [0, 3, 8]], features[1][:, [5, 1, 1]]])
    assert torch.allclose(out, expected)


def test_group_points_matches_indexing():
    torch.manual_seed(4)
    points = torch.rand(2, 3, 9)
    idx = torch.tensor([[[0, 1], [2, 3], [4, 5]], [[6, 7], [8, 0], [1, 2]]])
    out = group_points(points, idx)
    assert out.shape == (2, 3, 3, 2)
    for b in range(2):
        for s in range(3):
            for k in range(2):
                assert torch.allclose(out[b, :, s, k], points[b, :, idx[b, s, k]])


def test_group_points_is_differentiable():
    points = torch.rand(1, 3, 6, requires_grad=True)
    idx = torch.tensor([[[0, 1], [2, 3]]])
    group_points(points, idx).sum().backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()


# --------------------------------------------------------------------------
# grouping modules
# --------------------------------------------------------------------------
def test_query_and_group_shapes_without_features():
    torch.manual_seed(6)
    xyz = torch.rand(2, 32, 3)
    new_xyz = xyz[:, :4]
    qag = QueryAndGroup(0.5, 8, use_xyz=True, ret_grouped_xyz=True, normalize_xyz=True)
    grouped_features, grouped_xyz = qag(xyz, new_xyz, features=None)
    assert grouped_xyz.shape == (2, 3, 4, 8)
    # coordinates-only input: no features to concatenate
    assert grouped_features.shape == (2, 3, 4, 8)
    # normalised offsets are measured in radii, so they cannot exceed 1
    assert grouped_xyz.abs().max() <= 1.0 + 1e-6


def test_query_and_group_concatenates_features_and_xyz():
    torch.manual_seed(7)
    xyz = torch.rand(1, 20, 3)
    features = torch.rand(1, 2, 20)
    new_xyz = xyz[:, :3]
    qag = QueryAndGroup(1.0, 4, use_xyz=True, ret_grouped_xyz=True)
    grouped, _ = qag(xyz, new_xyz, features)
    assert grouped.shape == (1, 2 + 3, 3, 4)  # colour channels then xyz
