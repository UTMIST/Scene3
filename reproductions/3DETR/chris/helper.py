"""Shared helpers for loading SUN RGB-D annotations."""
from pathlib import Path
import numpy as np
import scipy.io

# reproductions/3DETR folder, found from this file's own location
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "rawData"
META_PATH = DATA_ROOT / "Metadata" / "SUNRGBDMeta.mat"


def load_meta():
    """Load the annotation file and return the list of frames (one per photo)."""
    print("Loading annotations (may take a while)...")
    meta = scipy.io.loadmat(META_PATH, squeeze_me=True, struct_as_record=False)
    return meta["SUNRGBDMeta"]


def find_frame(frames, scene_suffix):
    """Return the frame whose name ends with e.g. 'b3dodata/img_0063'."""
    for f in frames:
        if f.sequenceName.endswith(scene_suffix):
            return f
    raise ValueError(f"No frame found for {scene_suffix}")


def get_boxes(frame):
    """Return the frame's ground-truth boxes as a list (even if there is only one)."""
    return list(np.atleast_1d(frame.groundtruth3DBB))