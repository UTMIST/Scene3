# 3DETR Reproduction

This directory contains our reproduction and experimentation work for **3DETR (3D Detection Transformer)**, a transformer-based model for 3D object detection from point clouds.

## Directory Structure

```text
reproductions/3DETR/
├── src/
│   ├── dataset/
│   │   ├── loader.py       # Load RGB, depth, and camera parameters
│   │   ├── preprocess.py   # Construct and visualize point clouds
│   │   ├── writer.py       # Save processed data
│   │   └── visualize.py    # Point cloud visualization
│   ├── model/
│   │   ├── ops.py          # Point cloud operations: ball query, farthest point sampling
│   │   ├── layers.py       # SharedMLP, GenericMLP and the convolutions and norms they use
│   │   ├── set_abstraction.py  # Pre-transformer pipeline to find and encode 2048 evenly spaced points (PointnetSAModuleVotes)
│   │   ├── transformer.py  # Positional encoders and transformer blocks
│   │   └── model_3detr.py  # Build Model3DETR, define BoxProcessor for model outputs. No training code
│   ├── utils/
│   │   └── pc_util.py      # shift_scale_points, scale_points
│   └── dataset_config.py   # num_semcls, num_angle_bin, box corners
├── notebooks/              # Exploratory notebooks
├── tests/                  # Point-cloud loader and model checks
├── ATTRIBUTION.md          # Upstream commit and list of deviations
├── requirements.txt        # Python dependencies
└── README.md
```

The raw datasets are stored separately in the Scene³ repository to avoid duplication:

```text
Scene3/
└── data/
    ├── raw/
    │   └── SUNRGBD/
    └── processed/
```

## Getting Started

### 1. Navigate to the Reproduction Directory

From the Scene³ repository root:

```bash
cd reproductions/3DETR
```

### 2. Create and Activate a Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download and extract the SUN RGB-D dataset into the shared data directory:

```text
Scene3/data/raw/SUNRGBD/
```

The expected structure includes:

```text
SUNRGBD/
├── kv1/
│   ├── b3dodata/
│   └── NYUdata/
├── kv2/
├── realsense/
└── xtion/
```

The preprocessing script expects the dataset at this location relative to the repository root.

## Running the Demo

The current demo loads RGB images, depth maps, camera intrinsics, and extrinsics from SUN RGB-D, constructs colored 3D point clouds, and displays them using Open3D.

From `reproductions/3DETR/`, with the virtual environment activated:

```bash
python -m src.dataset.preprocess
```

To adjust the number of scenes processed, modify these parameters inside `src/dataset/preprocess.py`:

```python
START_SCENE = 0
NUM_SCENES = 2
```

The script processes the selected number of scenes from each available sensor directory.

**Note:** Run the script using `python -m`, not `python src/dataset/preprocess.py`, because the package uses relative imports.

## The Model

The network is a port of [facebookresearch/3DETR](https://github.com/facebookresearch/3DETR) at commit `a5d1aad`, reorganised so the model can be imported without a training loop. `ATTRIBUTION.md` lists every deviation from upstream.

| Module | Contents |
|---|---|
| `src/model/ops.py` | Farthest-point sampling, ball query, grouping |
| `src/model/layers.py` | `SharedMLP`, `GenericMLP`, `Conv2d`, `BatchNormDim1Swap`, `get_clones` |
| `src/model/set_abstraction.py` | `PointnetSAModuleVotes`, stage 1 |
| `src/model/transformer.py` | Fourier positional encoding, encoder/decoder layers and stacks |
| `src/model/model_3detr.py` | `Model3DETR`, `BoxProcessor`, `build_3detr` |

### Stages

Three stages plus a set of prediction heads. These numbers describe the model,
not the project: everything in this directory is project stage 2, the 3DETR model
port, and the stages below are the parts it is built from. The docstrings in
`src/` refer to them by number, so the numbering is fixed here.

| Stage | Module | What it does | Output |
|---|---|---|---|
| 1, pre-encoder | `ops.py`, `set_abstraction.py` | sample spread-out centres, group a neighbourhood around each, pool each neighbourhood into one vector | `(B, 256, 2048)` features, `(B, 2048, 3)` centres |
| 2, encoder | `transformer.py` | self-attention over the 2048 centres | `(2048, B, 256)` |
| 3, decoder | `transformer.py` | queries attend to each other, then to stage 2's features | `(256, B, 256)` |
| heads | `model_3detr.py` | a class, a centre offset, a size and an angle per query, after every decoder layer | `(l, B, 256, C)` |

`B` is the batch size, `l` the number of decoder layers, and `C` the output width: the box dimensions plus the class scores.

Stage 1 reads 8192 points and writes 2048 described locations. Stage 3 takes 256 of those locations as its queries, so a box can always be traced back to a real point in the scan. The heads are not a stage: they read the decoder's output at every layer, which is why their output carries a leading layer axis.

The point operations are pure PyTorch rather than the original CUDA extensions, so nothing needs compiling. Farthest-point sampling is a Python loop over the number of samples, which is fine at a few thousand points and noticeably slow beyond that.

### Shape contracts

The annotations carry shapes, not just dtypes:

```python
def forward(self, xyz: Float[Tensor, "b n 3"]) -> Float[Tensor, "b c m"]:
```

Inside `src/`, a dotted axis is shared across the whole call, so `"b"` in one argument and `"b"` in the next must be the same value, and a component that can take any width uses a quoted name such as `"*enc_heads"`. Those strings are read by jaxtyping, which only enforces them when beartype is installed and the import hook is active. Run the tests with the hook on and every call into `src/model/` is shape-checked:

```bash
JAXTYPING=1 python -m pytest -q tests
```

The hook costs about ten percent on this suite (3.1 s to 3.5 s) and catches transposed tensors, which mypy cannot: it erases `Float[Tensor, "b n 3"]` to `Tensor` and checks only that something is a tensor. Without `JAXTYPING=1` the annotations are documentation, checked for syntax but not for values.

### Tensor conventions

Shapes alternate inside the model, which is the usual source of silent errors:

- point clouds: `(B, N, 3)` coordinates, `(B, C, N)` features
- encoder: `(N, B, C)` in, `(xyz, features, indices)` out
- decoder: `(num_queries, B, C)` in and out
- head outputs: `(num_layers, B, num_queries, C)`

### Data contract

Coordinates are passed through to the box predictions unchanged, so a scene given in metres produces boxes in metres, and a scene normalised to a unit cube produces boxes as fractions of that cube. Show the model the same convention the checkpoint was trained with. The `masked` encoder masks attention by distance, so it depends on the units too. It stores squared radii for `0.4`, `0.8` and `1.2` but compares them against unsquared distances, so the thresholds actually in force are `0.16`, `0.64` and `1.44` in the points' units. On ScanNetV2, which is in metres, that is 16 cm, 64 cm and 1.44 m. The set-abstraction radius of `0.2` in stage 1 assumes the unit cube the checkpoints were trained on.

### Not ported

`criterion.py` (Hungarian matcher and loss), `engine.py`, `main.py`, `optimizer.py`, the feature-propagation and multi-scale set-abstraction modules, and the pretrained checkpoints. The model builds, runs and backpropagates end to end without them.

## Running the Tests

The tests verify that the SUN RGB-D loader reads RGB, depth, intrinsics, and `Rtilt` correctly. They also check that point-cloud geometry follows the MATLAB toolbox’s one-based pixel indexing, `(X, Z, -Y)` axis order, and gravity alignment.

From `reproductions/3DETR/`, activate the virtual environment and install the dependencies with `python -m pip install -r requirements.txt`. Then run the point-cloud tests.

```bash
python -m pytest -v -s tests
```

`-v` lists each test and its result. `-s` shows the verification logs.

The tests use the local SUN RGB-D scene `kv1/b3dodata/img_0063` by default. To check another scene, pass the path to its folder.

```bash
python -m pytest -v -s tests --scene-dir /path/to/scene
```

The model checks in `tests/test_ops.py` and `tests/test_model.py` need no dataset. They build a deliberately small model on CPU, compare every point operation against a naive reference, and assert that shapes, output ranges and gradients are correct. This is the fast loop to run while working on the model.

To check the shape contracts as well, install `beartype` (it is in `requirements.txt`) and set `JAXTYPING=1`. See [Shape contracts](#shape-contracts).

```bash
python -m pytest -q tests/test_ops.py tests/test_model.py
```
