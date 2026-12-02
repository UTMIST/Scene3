import numpy as np
from chris.helper import DATA_ROOT
from src.dataset.loader import get_scene_paths, load_rgb, load_depth, load_intrinsics, load_rtilt
from src.dataset.visualize import visualize_point_cloud

SCENE_DIR = DATA_ROOT / "SUNRGBD" / "kv1" / "b3dodata" / "img_0063"


def make_cloud(depth, rgb, K, Rtilt, upright):
    """Depth image -> (N, 3) points and (N, 3) colours. upright=True uses the label frame."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))   # pixel column / row numbers

    Z = depth
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    points = np.stack((X, Z, -Y), axis=-1)   # right, forward, up

    valid = Z > 0                                 # drop pixels with no depth
    points = points[valid] @ Rtilt.T
    return points, rgb[valid]


if __name__ == "__main__":
    paths = get_scene_paths(SCENE_DIR)
    rgb = load_rgb(paths["rgb"])
    depth = load_depth(paths["depth"])
    K = load_intrinsics(paths["intrinsics"])
    Rtilt = load_rtilt(paths["extrinsics"])

    for upright in [False, True]:
        points, colors = make_cloud(depth, rgb, K, Rtilt, upright)
        print("upright =", upright, "| z range:", points[:, 2].min().round(2), "to", points[:, 2].max().round(2))
        visualize_point_cloud(points, colors, window_name=f"upright={upright}")