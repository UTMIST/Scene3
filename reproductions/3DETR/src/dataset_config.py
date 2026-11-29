"""Dataset-side configuration that the model needs.

Contents
--------
- DatasetConfig: the three things the model reads, num_semcls, num_angle_bin
  (12 by default) and box_parametrization_to_corners.
- SunrgbdDatasetConfig: the same with SUN RGB-D's values.

Living outside src.model and src.dataset keeps the model from importing dataset
code.

Box convention, the SUN RGB-D one: axis-aligned in a local frame, angle a
rotation about the vertical axis, size the full extent along each axis. Check it
against real annotations before relying on it, because a flipped sign here is
invisible in the loss and obvious only in mAP.
"""

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

__all__ = ["DatasetConfig", "SunrgbdDatasetConfig"]


@dataclass
class DatasetConfig:
    """Model-facing dataset parameters."""

    num_semcls: int
    num_angle_bin: int = 12

    def box_parametrization_to_corners(
        self,
        box_center_unnorm: Float[Tensor, "b nq 3"],
        box_size_unnorm: Float[Tensor, "b nq 3"],
        box_angle: Float[Tensor, "b nq"],
    ) -> Float[Tensor, "b nq 8 3"]:
        """Corner offsets of a rotated box.

        Parameters
        ----------
        box_center_unnorm : torch.Tensor
            (B, nq, 3) centres in metres.
        box_size_unnorm : torch.Tensor
            (B, nq, 3) full extents in metres.
        box_angle : torch.Tensor
            (B, nq) rotation about the y axis, in radians.

        Returns
        -------
        torch.Tensor
            (B, nq, 8, 3) corners in metres.
        """
        device = box_center_unnorm.device
        dtype = box_center_unnorm.dtype

        # local corners at +-size/2, in a fixed order
        signs = torch.tensor(
            [
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, -1],
                [-1, 1, 1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, -1],
                [1, 1, 1],
            ],
            device=device,
            dtype=dtype,
        )  # (8, 3)
        local = signs.view(1, 1, 8, 3) * 0.5 * box_size_unnorm.unsqueeze(2)

        angle = box_angle.unsqueeze(-1).unsqueeze(-1)  # (B, nq, 1, 1)
        cos, sin = torch.cos(angle), torch.sin(angle)
        zeros = torch.zeros_like(cos)
        ones = torch.ones_like(cos)

        # rotation about y, matching utils.pc_util.roty upstream
        rot = torch.cat(
            [
                torch.cat([cos, zeros, sin], dim=-1),
                torch.cat([zeros, ones, zeros], dim=-1),
                torch.cat([-sin, zeros, cos], dim=-1),
            ],
            dim=-2,
        )  # (B, nq, 3, 3)

        rotated = torch.matmul(local, rot.transpose(-1, -2))
        return rotated + box_center_unnorm.unsqueeze(2)


class SunrgbdDatasetConfig(DatasetConfig):
    """Defaults for SUN RGB-D as used by 3DETR."""

    def __init__(self, num_angle_bin: int = 12) -> None:
        super().__init__(num_semcls=37, num_angle_bin=num_angle_bin)
