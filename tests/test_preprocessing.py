import math
import random
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.dataset.loader import load_frames
from src.dataset.preprocessing import compute_output_size, preprocess, DEFAULT_PIXEL_LIMIT, DEFAULT_PATCH



def reference_target_size(w, h, pixel_limit=DEFAULT_PIXEL_LIMIT, patch=DEFAULT_PATCH):
    """Speed3R's sizing rule from load_images_as_tensor, rewritten for comparison."""
    scale = math.sqrt(pixel_limit / (w * h)) if w * h > 0 else 1
    w_target, h_target = w * scale, h * scale
    k, m = round(w_target / patch), round(h_target / patch)
    while (k * patch) * (m * patch) > pixel_limit:
        if k / m > w_target / h_target:
            k -= 1
        else:
            m -= 1
    return max(1, k) * patch, max(1, m) * patch


def target_size(w, h, **kwargs):
    """Run compute_output_size on a stand-in object that only has .size, like a PIL image."""
    return compute_output_size(SimpleNamespace(size=(w, h)), **kwargs)


def random_sizes(n=500, seed=0, max_aspect=4):
    """Image sizes from 32 to 4000 px per side, with aspect ratios up to max_aspect:1."""
    rng = random.Random(seed)
    sizes = []
    while len(sizes) < n:
        w, h = rng.randint(32, 4000), rng.randint(32, 4000)
        if max(w, h) / min(w, h) <= max_aspect:
            sizes.append((w, h))
    return sizes


def solid(color, size=(640, 480)):
    """A solid-color RGB PIL image."""
    return Image.new("RGB", size, color)


# compute_output_size

@pytest.mark.parametrize("w, h, patch, expected", [
    (640, 480, 56, (560, 448)),
    (640, 480, 14, (574, 434)),
    (100, 100, 56, (504, 504)),
])
def test_known_sizes(w, h, patch, expected):
    """Check sizes worked out by hand."""
    assert target_size(w, h, patch=patch) == expected


@pytest.mark.parametrize("patch", [14, 56])
def test_multiple_of_patch_and_within_limit(patch):
    """Check the two output rules for many input sizes."""
    for w, h in random_sizes():
        W, H = target_size(w, h, patch=patch)
        assert isinstance(W, int) and isinstance(H, int), (w, h)
        assert W % patch == 0 and H % patch == 0, (w, h, W, H)
        assert W * H <= DEFAULT_PIXEL_LIMIT, (w, h, W, H)


@pytest.mark.parametrize("patch", [14, 56])
def test_each_side_within_one_patch_of_exact_scale(patch):
    """Check that the aspect ratio is kept: each side is less than one patch from the exact scaled size."""
    for w, h in random_sizes():
        W, H = target_size(w, h, patch=patch)
        scale = math.sqrt(DEFAULT_PIXEL_LIMIT / (w * h))
        assert abs(W - w * scale) < patch, (w, h, W)
        assert abs(H - h * scale) < patch, (w, h, H)


def test_small_image_is_upscaled():
    """Check that a small image is enlarged to near the pixel limit, not left as-is."""
    W, H = target_size(100, 100, patch=DEFAULT_PATCH)
    assert W * H > 0.9 * DEFAULT_PIXEL_LIMIT


def test_overshoot_is_trimmed():
    """Check an input whose first rounding exceeds the limit, so the while loop must run."""
    patch = 56
    scale = math.sqrt(DEFAULT_PIXEL_LIMIT / (1920 * 1080))
    k, m = round(1920 * scale / patch), round(1080 * scale / patch)
    assert (k * patch) * (m * patch) > DEFAULT_PIXEL_LIMIT, "Input no longer triggers the loop"
    assert target_size(1920, 1080, patch=patch) == (672, 336)


@pytest.mark.parametrize("patch", [14, 56])
def test_matches_speed3r_formula(patch):
    """Check that our size equals Speed3R's for many input sizes."""
    mismatches = [
        (w, h, target_size(w, h, patch=patch), reference_target_size(w, h, patch=patch))
        for w, h in random_sizes(2000)
        if target_size(w, h, patch=patch) != reference_target_size(w, h, patch=patch)
    ]
    print(f"{len(mismatches)} mismatches, first few: {mismatches[:3]}")
    assert not mismatches


@pytest.mark.parametrize("w, h, patch", [(3126, 32, 56), (100000, 1, 14)])
def test_extreme_aspect_matches_speed3r(w, h, patch):
    """Very wide images: the short side shrinks to 0 patches, max(1, .) puts it back to 1,
    and the result goes over the pixel limit. Speed3R does the same, so we only check that we match it."""
    W, H = target_size(w, h, patch=patch)
    print(f"{w}x{h} -> {W}x{H} = {W * H:,} px")
    assert H == patch
    assert (W, H) == reference_target_size(w, h, patch=patch)


# preprocess

RGB_FRAMES = [solid((255, 0, 0)), solid((0, 255, 0)), solid((0, 0, 255))]


def test_preprocess_shape_and_dtype():
    """Check (N, 3, H, W) float32 output with H, W from compute_output_size."""
    W, H = target_size(640, 480)
    tensor = preprocess(RGB_FRAMES)
    assert tensor.shape == (3, 3, H, W)
    assert tensor.dtype == torch.float32


def test_preprocess_value_range():
    """Check that pixels are scaled to [0, 1] by dividing by 255."""
    tensor = preprocess([solid((128, 128, 128))])
    assert tensor.min() >= 0 and tensor.max() <= 1
    torch.testing.assert_close(tensor, torch.full_like(tensor, 128 / 255), rtol=0, atol=1 / 255)


def test_preprocess_channel_order():
    """Check that the red, green and blue images land in channels 0, 1 and 2."""
    channel_means = preprocess(RGB_FRAMES).mean(dim=(2, 3))
    torch.testing.assert_close(channel_means, torch.eye(3), rtol=0, atol=1 / 255)


def test_preprocess_keeps_frame_order():
    """Check that frame i of the output comes from frame i of the input."""
    frames = [solid((v, v, v)) for v in (0, 100, 200)]
    means = preprocess(frames).mean(dim=(1, 2, 3))
    torch.testing.assert_close(means, torch.tensor([0, 100, 200]) / 255, rtol=0, atol=1 / 255)


def test_preprocess_uses_first_frame_size():
    """Check that frames of other sizes are resized to the first frame's target."""
    frames = [solid(0, (640, 480)), solid(0, (300, 500)), solid(0, (1920, 1080))]
    W, H = target_size(640, 480)
    assert preprocess(frames).shape == (3, 3, H, W)


def test_preprocess_does_not_modify_input():
    """Check that the caller's PIL images keep their original size."""
    frames = [solid(0, (640, 480))]
    preprocess(frames)
    assert frames[0].size == (640, 480)


def test_preprocess_empty():
    """Check that no frames returns an empty tensor."""
    assert preprocess([]).numel() == 0


@pytest.mark.parametrize("patch", [14, 56])
def test_preprocess_output_size(patch):
    """Check that preprocess resizes frames to compute_output_size."""
    frames = [solid((255, 0, 0), (640, 480)), solid((0, 255, 0), (640, 480))]
    W, H = compute_output_size(frames[0], patch=patch)
    tensor = preprocess(frames, patch=patch)
    assert tensor.shape[-2:] == (H, W)
    assert H % patch == 0 and W % patch == 0
    assert H * W <= DEFAULT_PIXEL_LIMIT
