import cv2
import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def make_image():
    """Write a solid-color image file and return its path."""
    def _make(path, color=(0, 0, 0), size=(64, 48), mode="RGB"):
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "L":
            color = color[0]
        elif mode == "RGBA":
            color = (*color, 255)
        Image.new(mode, size, color).save(path)
        return path
    return _make


@pytest.fixture
def make_video():
    """Write an .mp4 whose frame i is the color returned by color_of(i)."""
    def _make(path, num_frames=30, size=(64, 48), color_of=lambda i: (i * 8,) * 3):
        w, h = size
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        assert writer.isOpened(), "OpenCV cannot write mp4v video"
        for i in range(num_frames):
            r, g, b = color_of(i)
            frame = np.full((h, w, 3), (b, g, r), dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return path
    return _make
