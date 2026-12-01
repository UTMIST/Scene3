# Attribution

The model code in this directory is adapted from **3DETR: An Efficient Transformer
for 3D Object Detection** by Ishan Misra, Rohit Girdhar and Armand Joulin
(NeurIPS 2021), released by Meta Research under the Apache License 2.0.

- Upstream repository: <https://github.com/facebookresearch/3DETR>
- Upstream commit used: `a5d1aadfdde245d68fc1bde9e67a1d344d4ecc47`
- Upstream licence: Apache License 2.0 (see the upstream `LICENSE` file)

The point operations trace further back to
[erikwijmans/Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch),
which is where `pointnet2_utils.py` and `pointnet2_modules.py` originate in the
upstream tree.

## What was ported, and from where

| Local file | Upstream file |
|---|---|
| `src/model/ops.py` | `third_party/pointnet2/pointnet2_utils.py` |
| `src/model/layers.py` | `third_party/pointnet2/pytorch_utils.py`, `models/layers.py` |
| `src/model/set_abstraction.py` | `third_party/pointnet2/pointnet2_modules.py` |
| `src/model/transformer.py` | `models/transformer.py`, `models/position_embedding.py` |
| `src/model/model_3detr.py` | `models/model_3detr.py` |
| `src/utils/pc_util.py` | `utils/pc_util.py` |

## Deviations from upstream

These are deliberate. They are listed so that results can be compared against
upstream without re-deriving why two trees differ.

1. **The CUDA extensions are gone.** Upstream compiles `pointnet2_utils` and
   `pytorch_utils` as CUDA extensions. `src/model/ops.py` reimplements the
   operations the 3DETR model path uses in plain PyTorch, so the package
   imports and runs with no build step, on CPU, and on any GPU architecture.
   This costs speed: farthest-point sampling stays a Python loop over
   `npoint`, which matters only at large point counts.
2. **`TransformerEncoderLayer.forward_post` was fixed.** Upstream reads
   `self.use_norm_fn_on_input`, an attribute that is never assigned, so the
   function raises `AttributeError` if `normalize_before=False`. The port
   normalises unconditionally, which is what post-LayerNorm means. Every 3DETR
   configuration uses `normalize_before=True`, so this changes no published
   result.
3. **`PointnetSAModuleVotes` copies its `mlp` list.** Upstream does
   `mlp_spec = mlp` and then `mlp_spec[0] += 3`, mutating the caller's list in
   place. That is invisible in `build_preencoder`, which passes a fresh list,
   and corrupting for anyone who reuses one.
4. **`ball_query` returns `(B, S, K)`.** Upstream returns `(B, K, S)` because
   its kernel writes into a `(B, nsample, npoint)` buffer. The grouping helper
   here expects `(B, S, K)`, so the axis order follows the local convention
   rather than upstream's. Neighbours are still ordered by ascending distance
   and short balls still repeat the closest index, matching the kernel.
5. **`three_nn` returns squared distances**, as upstream's kernel does. It is
   not used by 3DETR, only by the feature-propagation modules.
6. **`dataset_config` moved out of the dataset code** into
   `src/dataset_config.py`, so `src.model` does not import `src.dataset`.
7. **No argument parsing, logging or checkpoint IO** in the model files.
   `build_3detr(args, dataset_config)` takes any object with the same
   attributes, which keeps the model importable from a notebook.

## Datasets

SUN RGB-D is downloaded and used under its own terms and is not redistributed
here. Its point clouds and annotations are read from `Scene3/data/raw/SUNRGBD`.
