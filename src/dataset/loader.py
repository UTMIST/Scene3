import os
import os.path as osp
import cv2
from PIL import Image

IMAGE_EXTS = ('.png', '.jpg', '.jpeg')
VIDEO_EXTS = ('.mp4')
IMAGE_FORMAT = 'RGB'

def read_images(path, interval=1) -> list[Image.Image]:
    """
    Read images from a directory or a file into a list of PIL.Image objects.
    """
    sources = []

    if interval < 1:
        raise ValueError(f"Invalid interval: {interval}")

    if osp.isdir(path):
        img_paths = sorted([x for x in os.listdir(path) if x.lower().endswith(IMAGE_EXTS)])

        for i in range(0, len(img_paths), interval):
            img_path = osp.join(path, img_paths[i])
            try:
                sources.append(Image.open(img_path).convert(IMAGE_FORMAT))
            except Exception as e:
                print(f"Could not load image {img_paths[i]}: {e}")
    elif osp.isfile(path) and path.lower().endswith(IMAGE_EXTS):
        try:
            sources.append(Image.open(path).convert(IMAGE_FORMAT))
        except Exception as e:
            print(f"Could not load image {path}: {e}")
    else:
        raise ValueError(f"Invalid image path: {path}")

    return sources


def read_video(path, interval=1) -> list[Image.Image]:
    """
    Read video frames from a file into a list of PIL.Image objects.
    """
    sources = []

    if interval < 1:
        raise ValueError(f"Invalid interval: {interval}")

    if path.lower().endswith(VIDEO_EXTS):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): raise IOError(f"Cannot open video file: {path}")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % interval == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sources.append(Image.fromarray(rgb_frame))
            frame_idx += 1
        cap.release()
    else:
        raise ValueError(f"Invalid video path: {path}")

    return sources


def load_frames(path, interval=None) -> list[Image.Image]:
    if osp.isdir(path) or path.lower().endswith(IMAGE_EXTS):
        return read_images(path, interval if interval is not None else 1)

    if path.lower().endswith(VIDEO_EXTS):
        return read_video(path, interval if interval is not None else 10)

    raise ValueError(f"Unsupported input: {path}")
