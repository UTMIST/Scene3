import numpy as np
import pytest

from src.dataset.loader import load_frames, read_images, read_video


def gray_value(img):
    """Mean intensity of a solid-gray image, used to identify which file or frame it was."""
    return float(np.asarray(img).mean())


def test_read_images_sorted_by_name(tmp_path, make_image):
    """Check plain sorted() order, so '10.png' comes before '2.png'."""
    for n in (0, 1, 2, 10):
        make_image(tmp_path / f"{n}.png", color=(n * 10,) * 3)
    frames = read_images(str(tmp_path))
    assert [gray_value(f) for f in frames] == [0, 10, 100, 20]


def test_read_images_interval(tmp_path, make_image):
    """Check that every interval-th file is kept, starting from the first."""
    for n in range(7):
        make_image(tmp_path / f"{n:03d}.png", color=(n * 10,) * 3)
    frames = read_images(str(tmp_path), interval=3)
    assert [gray_value(f) for f in frames] == [0, 30, 60]


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_read_images_converts_to_rgb(tmp_path, make_image, mode):
    """Check that grayscale and RGBA files come back as 3-channel RGB."""
    make_image(tmp_path / "img.png", color=(50, 50, 50), mode=mode)
    (img,) = read_images(str(tmp_path))
    assert img.mode == "RGB"


def test_read_images_channel_order(tmp_path, make_image):
    """Check that a red PNG stays red, not swapped to blue."""
    make_image(tmp_path / "red.png", color=(255, 0, 0))
    (img,) = read_images(str(tmp_path))
    assert img.getpixel((0, 0)) == (255, 0, 0)


def test_read_images_single_file(tmp_path, make_image):
    """Check that a path to one image returns that image."""
    path = make_image(tmp_path / "one.jpg", size=(40, 30))
    (img,) = read_images(str(path))
    assert img.size == (40, 30)


def test_read_images_invalid_path(tmp_path):
    """Check that a missing path raises instead of returning nothing."""
    with pytest.raises(ValueError):
        read_images(str(tmp_path / "missing"))


def test_read_video_channel_order(tmp_path, make_video):
    """Check the BGR -> RGB conversion with a red video."""
    path = make_video(tmp_path / "red.mp4", num_frames=3, color_of=lambda i: (255, 0, 0))
    frames = read_video(str(path))
    assert len(frames) == 3
    r, g, b = np.asarray(frames[0]).reshape(-1, 3).mean(axis=0)
    print(f"Decoded red frame mean RGB = ({r:.1f}, {g:.1f}, {b:.1f})")
    assert r > 200 and g < 50 and b < 50


def test_read_video_interval(tmp_path, make_video):
    """Check that frames 0, k, 2k, ... are kept, identified by their brightness."""
    path = make_video(tmp_path / "ramp.mp4", num_frames=30)
    frames = read_video(str(path), interval=10)
    values = [gray_value(f) for f in frames]
    print(f"Decoded frame brightness = {values}")
    np.testing.assert_allclose(values, [0, 80, 160], atol=3)


@pytest.mark.parametrize("interval", [0, -1])
def test_read_images_invalid_interval(tmp_path, make_image, interval):
    """Check that a zero or negative interval raises instead of crashing or returning nothing."""
    make_image(tmp_path / "a.png")
    with pytest.raises(ValueError):
        read_images(str(tmp_path), interval=interval)


@pytest.mark.parametrize("interval", [0, -1])
def test_read_video_invalid_interval(tmp_path, make_video, interval):
    """Check that a zero or negative interval raises instead of dividing by zero."""
    path = make_video(tmp_path / "v.mp4", num_frames=3)
    with pytest.raises(ValueError):
        read_video(str(path), interval=interval)


def test_load_frames_default_intervals(tmp_path, make_image, make_video):
    """Check the default interval: 1 for folders, 10 for videos."""
    for n in range(5):
        make_image(tmp_path / "imgs" / f"{n}.png")
    video = make_video(tmp_path / "clip.mp4", num_frames=30)
    assert len(load_frames(str(tmp_path / "imgs"))) == 5
    assert len(load_frames(str(video))) == 3


def test_load_frames_explicit_interval(tmp_path, make_image, make_video):
    """Check that an explicit interval overrides both defaults."""
    for n in range(5):
        make_image(tmp_path / "imgs" / f"{n}.png")
    video = make_video(tmp_path / "clip.mp4", num_frames=30)
    assert len(load_frames(str(tmp_path / "imgs"), interval=2)) == 3
    assert len(load_frames(str(video), interval=1)) == 30