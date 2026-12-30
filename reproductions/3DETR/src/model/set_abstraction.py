import torch
import torch.nn as nn
from src.model.generic_MLP import GenericMLP

class SetAbstractionMLP(nn.Module):
    # Turns each group of neighbouring points into one feature vector
    def __init__(self, input_channels=3, output_channels=256):
        super().__init__()
        self.point_mlp = GenericMLP(
            input_dim=input_channels,
            hidden_dims=[64, 128],
            output_dim=output_channels,
            norm_fn_name="bn1d",
            activation="relu",
            use_conv=True,
            hidden_use_bias=False,
            output_use_bias=False,
            output_use_activation=True,
            output_use_norm=True,
        )
        self.output_channels = output_channels

    def forward(self, grouped_points):
        """
        
        Input shape: (B, C_in, M, K)
            B: batch size (# of point clouds)
            C_in: input to MLP, in this case 3 
            M: number of centroids 
            K: number of neighbor around centroid 
        
        Output: (B, C_out, M)
            C_out: output to MLP, in this case 256 
    
        """
        # grouped_points: (batch_size, input_channels, num_centroids, num_neighbors)
        batch_size, input_channels, num_centroids, num_neighbors = grouped_points.shape

        # Merge the groups so the MLP sees one long list of points
        flat_points = grouped_points.reshape(
            batch_size, input_channels, num_centroids * num_neighbors)
        flat_features = self.point_mlp(flat_points)

        # Split back into groups (-1 is inferred as output_channels)
        grouped_features = flat_features.reshape(
            batch_size, self.output_channels, num_centroids, num_neighbors)

        # Max pooling over the neighbors
        return grouped_features.max(dim=-1).values.permute(2, 0, 1)


def ball_query(radius, num_neighbors, all_points, centroids):
    """
    Input:
        radius: float, radius of the sphere around each centroid
        num_neighbours:  int, K as specified within the paper
        all_points: (B, N, 3)
        centroids: (B, M, 3)
            B: batch size (# of point clouds)
            N: number of points 
            M: number of centroids
            K: number of neighbors 

    Output: (B, M, K) tensor
    """

    # Compute distances as-well as the indices of the closest points 
    squared_distances = torch.cdist(centroids, all_points) ** 2
    closest_distances, neighbor_idx = squared_distances.topk(
        num_neighbors, dim=-1, largest=False)
    
    # Replace anything outside the ball with the closest point's index
    outside_radius = closest_distances > radius ** 2
    closest_idx = neighbor_idx[:, :, :1].expand_as(neighbor_idx)
    return torch.where(outside_radius, closest_idx, neighbor_idx)


def set_abstraction(all_points, centroids, set_abstraction_mlp,
                    radius=0.2, num_neighbors=64):
    """
    Input: 
        all_points: (B, N, 3)
        centroids: (B, M, 3)
        set_abstraction_mlp: SetAbstractionMLP, The set abstraction MLP object 
        radius: float, radius of sphere around each centroid 
        num_neighbors: int, the maximum number of neighbors or K. 
    
    Output: (B, C_out, M)
        C_out: output channels of set_abstraction_mlp
    """
    
    neighbor_idx = ball_query(radius, num_neighbors, all_points, centroids)

    # Which point cloud each index belongs to: (batch_size, 1, 1)
    cloud_idx = torch.arange(all_points.shape[0], device=all_points.device)[:, None, None]
    neighbor_points = all_points[cloud_idx, neighbor_idx]  # (batch, centroids, neighbors, 3)
    
    # Coordinates relative to each group's centroid and divide by radius to get [-1,1] range 
    relative_points = (neighbor_points - centroids[:, :, None])/radius

    # Move coordinates into the channel position, then run the MLP
    return set_abstraction_mlp(relative_points.permute(0, 3, 1, 2))

# Demonstration of Set Abstraction Layer with randomized points and centroids

if __name__ == "__main__":
    batch_size, num_points, num_centroids = 2, 1000, 128
    all_points = torch.rand(batch_size, num_points, 3)

    # Random sampling as a stand-in for furthest point sampling
    random_idx = torch.stack(
        [torch.randperm(num_points)[:num_centroids] for _ in range(batch_size)])
    centroids = all_points[torch.arange(batch_size)[:, None], random_idx]

    set_abstraction_mlp = SetAbstractionMLP().eval()

    with torch.no_grad():
        features = set_abstraction(all_points, centroids, set_abstraction_mlp)
        assert features.shape == (batch_size, 256, num_centroids)
        assert torch.isfinite(features).all()

        # Shuffling the input points shouldn't change the output
        shuffle_idx = torch.randperm(num_points)
        shuffled_features = set_abstraction(all_points[:, shuffle_idx], centroids, set_abstraction_mlp)
        assert torch.allclose(features, shuffled_features, atol=1e-5)
    