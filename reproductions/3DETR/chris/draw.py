import itertools
import numpy as np
import open3d as o3d
from chris.helper import load_meta, find_frame, get_boxes, DATA_ROOT
from chris.cloud import make_cloud
from src.dataset.loader import get_scene_paths, load_rgb, load_depth, load_intrinsics, load_rtilt

SCENE = "b3dodata/img_0063"

# All 8 sign combinations: (+,+,+), (+,+,-), ... one per corner
SIGNS = list(itertools.product([1, -1], repeat=3))

# Two corners share an edge if their signs differ in exactly one position -> 12 edges
EDGES = [[i, j] for i in range(8) for j in range(i + 1, 8)
         if sum(a != b for a, b in zip(SIGNS[i], SIGNS[j])) == 1]


def box_corners(centroid, basis, coeffs):
    """corner = centroid + s1*c1*e1 + s2*c2*e2 + s3*c3*e3, for every sign combination."""
    corners = []
    for s in SIGNS:
        corner = centroid.copy()
        for i in range(3):
            corner = corner + s[i] * coeffs[i] * basis[i]    # basis[i] = row i = direction i
        corners.append(corner)
    return np.array(corners)


def box_lineset(corners, color):
    """Open3D wireframe from 8 corners and the 12 EDGES."""
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(corners)
    lines.lines = o3d.utility.Vector2iVector(EDGES)
    lines.paint_uniform_color(color)
    return lines


if __name__ == "__main__":
    # --- Load labels for this scene ---
    frames = load_meta()
    frame = find_frame(frames, SCENE)

    # --- Build the upright point cloud ---
    paths = get_scene_paths(DATA_ROOT / frame.sequenceName)
    points, colors = make_cloud(
        load_depth(paths["depth"]), load_rgb(paths["rgb"]),
        load_intrinsics(paths["intrinsics"]), load_rtilt(paths["extrinsics"]),
        upright=True,
    )
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)

    # --- One red box per object ---
    geometries = [pcd]
    for b in get_boxes(frame):
        corners = box_corners(
            np.asarray(b.centroid, dtype=float),
            np.asarray(b.basis, dtype=float),
            np.asarray(b.coeffs, dtype=float),
        )
        print(b.classname, "-> corners from", corners.min(0).round(2), "to", corners.max(0).round(2))
        geometries.append(box_lineset(corners, [1, 0, 0]))

    o3d.visualization.draw_geometries(geometries, window_name=frame.sequenceName)