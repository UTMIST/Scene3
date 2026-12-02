import numpy as np
from chris.helper import load_meta, find_frame, get_boxes, DATA_ROOT
from src.dataset.loader import load_rtilt, load_intrinsics, get_scene_paths

SCENE = "b3dodata/img_0063"

frames = load_meta()
frame = find_frame(frames, SCENE)
print("Scene:", frame.sequenceName)

# --- The boxes ---
for b in get_boxes(frame):
    print("\nclass:   ", b.classname)
    print("centroid:", np.round(b.centroid, 2))
    print("coeffs:  ", np.round(b.coeffs, 2))
    print("basis:\n", np.round(b.basis, 2))

# --- Compare camera data: label file vs Alex's loader ---
scene_dir = DATA_ROOT / frame.sequenceName       # e.g. rawdata/SUNRGBD/kv1/b3dodata/img_0063
paths = get_scene_paths(scene_dir)
print("\nRtilt (labels):\n", np.round(frame.Rtilt, 4))
print("Rtilt (Alex's loader):\n", np.round(load_rtilt(paths["extrinsics"]), 4))
print("K (labels):\n", np.round(frame.K, 2))
print("K (Alex's loader):\n", np.round(load_intrinsics(paths["intrinsics"]), 2))