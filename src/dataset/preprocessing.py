import math
import torch
from PIL import Image
from torchvision import transforms

from .loader import load_frames


DEFAULT_PIXEL_LIMIT = 255000
DEFAULT_PATCH = 14

def compute_output_size(img, pixel_limit=DEFAULT_PIXEL_LIMIT, patch=DEFAULT_PATCH) -> tuple[int, int]:
    """compute the output size of the image for the model"""
    w, h = img.size

    # scale h and w to keep the image size within the pixel limit
    scale = math.sqrt(pixel_limit / (h * w)) if h*w > 0 else 1
    w_target, h_target = w * scale, h * scale
    k, m = round(w_target / patch), round(h_target / patch)
    while (k*round(patch)) * (m*round(patch)) > pixel_limit:
        if k/m > w_target/h_target:
            k -= 1
        else:
            m -= 1
    
    TARGET_W, TARGET_H = max(1, k) * patch, max(1, m) * patch
    return TARGET_W, TARGET_H

def preprocess(sources, pixel_limit=DEFAULT_PIXEL_LIMIT, patch=DEFAULT_PATCH) -> torch.Tensor:
    """transform the images into tensors of shape (N, C, H, W)"""

    if not sources:
        print("No images were successfully processed.")
        return torch.empty(0)

    TARGET_W, TARGET_H = compute_output_size(sources[0], pixel_limit, patch)

    tensor_list = []
    to_tensor_transform = transforms.ToTensor()

    for img_source in sources:
        try:
            img_source = img_source.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
            tensor_list.append(to_tensor_transform(img_source))
        except Exception as e:
            print(f"Error processing image {img_source}: {e}")
            continue
    
    return torch.stack(tensor_list, dim=0)


def load_images_as_tensor(path, interval=None, pixel_limit=DEFAULT_PIXEL_LIMIT, patch=DEFAULT_PATCH) -> torch.Tensor:
    """end to end processing of images into tensors for Speed3R format."""
    return preprocess(load_frames(path, interval), pixel_limit, patch)