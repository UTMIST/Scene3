import torch
from src.model.set_abstraction import SetAbstractionMLP, set_abstraction, ball_query

# Test if points outside the ball query radius are replaced with the closest point's index 
def test_points_outside_radius_are_replaced():
    points = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [1.0, 0, 0]]])
    centroids = torch.tensor([[[0.0, 0, 0]]])

    idx = ball_query(0.2, 3, points, centroids)

    # Point 2 is too far away, so the closest point (0) takes its place
    assert idx.tolist() == [[[0, 1, 0]]]

# Runs set abstraction without tracking gradients
def run(points, centroids, mlp):
    with torch.no_grad():
        return set_abstraction(points, centroids, mlp)

# Creates two random point clouds, 128 centroids each, and an MLP in eval mode
def make_inputs():
    torch.manual_seed(0)
    points = torch.rand(2, 1000, 3)
    return points, points[:, :128], SetAbstractionMLP().eval()

# Checks that moving the points and centroids together leaves the features unchanged
def test_shifting_the_cloud_changes_nothing():
    points, centroids, mlp = make_inputs()
    shift = torch.tensor([0.5, -0.25, 1.0])
    assert torch.allclose(run(points, centroids, mlp),
                          run(points + shift, centroids + shift, mlp), atol=1e-4)

# Checks that reordering the centroids reorders the features the same way
def test_centroid_order_is_preserved():
    points, centroids, mlp = make_inputs()
    order = torch.randperm(128)
    assert torch.allclose(run(points, centroids, mlp)[:, :, order],
                          run(points, centroids[:, order], mlp), atol=1e-5)

# Checks that a cloud gets the same features whether it is processed alone or in a batch
def test_clouds_in_a_batch_are_independent():
    points, centroids, mlp = make_inputs()
    assert torch.allclose(run(points, centroids, mlp)[1:],
                          run(points[1:], centroids[1:], mlp), atol=1e-5)

# Checks that every parameter receives a finite gradient during backpropagation
def test_gradients_reach_every_weight():
    points, centroids, mlp = make_inputs()
    mlp.train()
    set_abstraction(points, centroids, mlp).sum().backward()
    for name, p in mlp.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name