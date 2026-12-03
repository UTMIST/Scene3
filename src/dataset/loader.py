import os
import os.path as osp
import cv2
from PIL import Image


def read_images(path, interval=1):
    sources = []

    if osp.isdir(path):
        img_paths = sorted([x for x in os.listdir(path) if x.lower().endswith(('.png', '.jpg', '.jpeg'))])

        for i in range(0, len(img_paths), interval):
            img_path = osp.join(path, img_paths[i])
            try:
                sources.append(Image.open(img_path).convert('RGB'))
            except Exception as e:
                print(f"Could not load image {img_paths[i]}: {e}")
    elif osp.isfile(path) and path.lower().endswith(('.png', '.jpg', '.jpeg')):
        try:
            sources.append(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Could not load image {img_path}: {e}")
    else:
        raise ValueError(f"Invalid image path: {path}")

    return sources


def read_video(path, interval=1):
    sources = []

    if path.lower().endswith('.mp4'):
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


    