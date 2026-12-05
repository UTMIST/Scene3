# Image Processing Plan

## Goal

Turn RGB input into the tensor format that [Speed3R](https://github.com/Visual-AI/speed3r) expects, without running the model.

Supported inputs:

- A folder of RGB images (`.png`, `.jpg`, `.jpeg`)
- A video file, sampled every `interval` frames

Output: a `float32` tensor of shape `(N, 3, H, W)` with values in `[0, 1]`. `H` and `W` are multiples of 56, and `H × W ≤ 255,000` pixels. This matches Speed3R's own `load_images_as_tensor` in `pi3/utils/basic.py`.

The pipeline works on any RGB images. SUN RGB-D will be our main dataset, but it is not required.

## Dependencies

| Package | Used for |
| --- | --- |
| `opencv-python` | Reading video frames |
| `pillow` | Reading and resizing images |
| `numpy` | Array handling |
| `torch`, `torchvision` | Building the output tensor |
| `pytest` | Tests |


## Functions

The pipeline has two stages. Frames are passed between them as a list of RGB `PIL.Image` objects.

### 1. Loading frames

| Function | Description |
| --- | --- |
| `read_images(folder, interval=1)` | List the image files in a folder, sort them by name, keep every `interval`-th file, and open each as RGB. Files are sorted with plain `sorted()`, as Speed3R does. |
| `read_video_frames(path, interval=10)` | Read every `interval`-th video frame and convert it from BGR to RGB. |
| `load_frames(path, interval=None)` | Call the right reader for a folder or a video. The default interval is 1 for folders and 10 for videos. |

### 2. Preprocessing

| Function | Description |
| --- | --- |
| `compute_target_size(w, h, pixel_limit=255000, patch=14)` | Find the output size: keep the aspect ratio, round each side to a multiple of `patch`, and stay within `pixel_limit`. |
| `preprocess(frames, pixel_limit=255000, patch=56)` | Compute the size from the first frame, resize every frame to it with LANCZOS, and stack the frames into a `(N, 3, H, W)` float tensor in `[0, 1]`. |

### 3. Putting it together

| Function | Description |
| --- | --- |
| `load_images_as_tensor(path, interval=None)` | `load_frames` followed by `preprocess`. |
| Command-line tool | `<path> -o out.pt [--interval K]` saves the tensor and the indices of the frames used. |

## Testing

- Tests generate their own images and a short video, so no dataset is needed.
- Each function gets its own tests: sort order, interval sampling, RGB channel order, output size rules, shape, dtype and value range.
- An end-to-end test checks that our output matches Speed3R's `load_images_as_tensor(path, interval, round_patch=56)` on the same input.
