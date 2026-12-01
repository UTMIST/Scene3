"""Generic, reshapable linear and convolutional layers and their helpers.

Contents
--------
- _ConvBase: conv, optional BatchNorm, optional activation, in that order.
- Conv2d: that block with a 1x1 kernel over (B, C, npoint, nsample), the one
  layout 3DETR needs.
- SharedMLP: a chain of those with one set of weights for every point, so a
  scene with a thousand objects costs no more parameters than one with ten.
- BatchNormDim1Swap: BatchNorm for (HW, N, C), permuting because nn.BatchNorm1d
  wants (N, C, L).
- GenericMLP: multi-layer perceptron of variable width, optional BatchNorm,
  optional LayerNorm on the last hidden layer, chosen activation. The prediction
  heads are built from this.
- get_clones: N independent deep copies of a module, for stacking layers.
- NORM_DICT, WEIGHT_INIT_DICT, ACTIVATION_DICT: name to constructor tables.

Where this sits: these are the parts every other model file assembles. The
pre-encoder is a SharedMLP, the prediction heads are GenericMLP, and the
transformer layers build their own Linear and LayerNorm from torch.

Two ports rather than new work: the Conv2d/SharedMLP block comes from
third_party/pointnet2/pytorch_utils.py in facebookresearch/3DETR (Apache-2.0,
commit a5d1aad), via erikwijmans/Pointnet2_PyTorch; GenericMLP, BatchNormDim1Swap,
the registries and get_clones come from upstream models/helpers.py.  Upstream's
Conv1d, Conv3d, FC and BatchNorm1d/2d/3d are not ported: nothing on the 3DETR
path builds them.
"""

from functools import partial
import copy
from collections.abc import Callable, Sequence
from typing import Optional

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

# A weight initialiser such as nn.init.kaiming_normal_: it writes into the
# tensor it is given and returns nothing.  The ellipsis allows the optional
# extra arguments those initialisers take (gain, fan mode, nonlinearity).
# An activation is a module instance such as nn.ReLU(inplace=True), or
# None for no activation.
InitFn = Callable[..., None]
Activation = Optional[nn.Module]

__all__ = [
    "Conv2d",
    "SharedMLP",
    "BatchNormDim1Swap",
    "GenericMLP",
    "ACTIVATION_DICT",
    "NORM_DICT",
    "WEIGHT_INIT_DICT",
    "get_clones",
]


# --------------------------------------------------------------------------
# Ported from third_party/pointnet2/pytorch_utils.py
# --------------------------------------------------------------------------
class _ConvBase(nn.Sequential):
    """Conv, then optional BatchNorm, then optional activation.

    Where: the template Conv2d fills in. Order matters:
    the convolution mixes numbers, the norm rescales them, the activation bends
    them.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        kernel_size: tuple[int, ...],
        stride: tuple[int, ...],
        padding: tuple[int, ...],
        dilation: tuple[int, ...],
        activation: Activation,
        bn: bool,
        init: Optional[InitFn],
        conv: Optional[type[nn.Module]] = None,
        batch_norm: Optional[type[nn.Module]] = None,
        preact: bool = False,
        name: str = "",
    ) -> None:
        super().__init__()

        # a norm followed by no activation is pointless, so drop the norm
        bn = bn and activation is not None
        conv = conv if conv is not None else nn.Conv2d
        batch_norm = batch_norm if batch_norm is not None else nn.BatchNorm2d

        conv_kwargs = dict(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=not bn,
        )

        if preact:
            if bn:
                self.add_module(name + "bn", batch_norm(in_size))
            if activation is not None:
                self.add_module(name + "act", activation)

        self.add_module(name + "conv", conv(in_size, out_size, **conv_kwargs))

        if not preact:
            if bn:
                self.add_module(name + "bn", batch_norm(out_size))
            if activation is not None:
                self.add_module(name + "act", activation)

        self.reset_parameters(init)

    def reset_parameters(self, init: Optional[InitFn]) -> None:
        if init is not None:
            init(
                self[
                    0 if not isinstance(self[0], nn.modules.batchnorm._BatchNorm) else 1
                ].weight
            )


class Conv2d(_ConvBase):
    """1x1 convolution over (B, C, npoint, nsample).

    Where: inside the pre-encoder, where the extra axis is the neighbours of a
    centre. Still 1x1, so neighbours are mixed by the network's next layer
    rather than by the kernel; the last layer then takes a max over them.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        kernel_size: tuple[int, ...] = (1, 1),
        stride: tuple[int, ...] = (1, 1),
        padding: tuple[int, ...] = (0, 0),
        dilation: tuple[int, ...] = (1, 1),
        activation: Activation = nn.ReLU(inplace=True),
        bn: bool = False,
        init: Optional[InitFn] = nn.init.kaiming_normal_,
        preact: bool = False,
        name: str = "",
    ) -> None:
        super().__init__(
            in_size,
            out_size,
            kernel_size,
            stride,
            padding,
            dilation,
            activation,
            bn,
            init,
            conv=nn.Conv2d,
            batch_norm=nn.BatchNorm2d,
            preact=preact,
            name=name,
        )


class SharedMLP(nn.Sequential):
    """Chain of 1x1 convolutions sharing weights across points.

    Where: the only learned operation in the pre-encoder, and the piece that
    turns raw neighbour coordinates into a description of a patch of surface.

    "Shared" means there is one set of weights for every point and every
    neighbourhood, not one per object, so a model trained on furniture still
    describes a doorframe sensibly.

    args is the full channel list, e.g. [6, 64, 128, 256] for three
    layers.  bn turns BatchNorm on for every layer except the first when
    preact is set, which is what upstream does.
    """

    def __init__(
        self,
        args: Sequence[int],
        bn: bool = False,
        activation: Activation = nn.ReLU(inplace=True),
        preact: bool = False,
        first: bool = False,
        name: str = "",
    ) -> None:
        super().__init__()
        for i in range(len(args) - 1):
            self.add_module(
                name + "layer{}".format(i),
                Conv2d(
                    args[i],
                    args[i + 1],
                    bn=(not first or not preact or (i != 0)) and bn,
                    activation=(
                        activation if (not first or not preact or (i != 0)) else None
                    ),
                    preact=preact,
                ),
            )


# --------------------------------------------------------------------------
# Ported from models/helpers.py
# --------------------------------------------------------------------------
class BatchNormDim1Swap(nn.BatchNorm1d):
    """BatchNorm over channels of a (HW, N, C) tensor.

    Where: the fix for a layout mismatch, used when a tensor of point
    descriptions has to pass through a layer that wants a different axis order.

    nn.BatchNorm1d wants (N, C, L), so the tensor is permuted in and
    back out again.
    """

    def forward(self, x: Float[Tensor, "b n c"]) -> Float[Tensor, "b n c"]:
        hw, n, c = x.shape
        x = x.permute(1, 2, 0)
        x = super().forward(x)
        return x.permute(2, 0, 1)


ACTIVATION_DICT = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "leakyrelu": partial(nn.LeakyReLU, negative_slope=0.1),
}

NORM_DICT = {
    "bn": BatchNormDim1Swap,
    "bn1d": nn.BatchNorm1d,
    "id": nn.Identity,
    "ln": nn.LayerNorm,
}

WEIGHT_INIT_DICT = {
    "xavier_uniform": nn.init.xavier_uniform_,
}


class GenericMLP(nn.Module):
    """MLP used by the 3DETR heads and projections.

    Where: the four prediction heads at the end of the model (class, centre
    offset, size, angle), plus the small projections that resize features
    between the encoder and decoder. Each head is this class with different
    output widths and a final activation or none.

    hidden_dims are applied in order, followed by the output layer.
    use_conv switches between nn.Linear on (B, N, C) and
    nn.Conv1d on (B, C, N); the 3DETR head path uses the conv form.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        norm_fn_name: Optional[str] = None,
        activation: str = "relu",
        use_conv: bool = False,
        dropout: Optional[float] = None,
        hidden_use_bias: bool = False,
        output_use_bias: bool = True,
        output_use_activation: bool = False,
        output_use_norm: bool = False,
        weight_init_name: Optional[str] = None,
    ) -> None:
        super().__init__()
        activation = ACTIVATION_DICT[activation]
        norm = None
        if norm_fn_name is not None:
            norm = NORM_DICT[norm_fn_name]
        if norm_fn_name == "ln" and use_conv:
            # LayerNorm has no channel-first form, GroupNorm with one group is
            # its per-sample equivalent
            norm = lambda x: nn.GroupNorm(1, x)

        if dropout is not None:
            if not isinstance(dropout, list):
                dropout = [dropout for _ in range(len(hidden_dims))]
        layers = []
        prev_dim = input_dim
        for idx, x in enumerate(hidden_dims):
            if use_conv:
                layer = nn.Conv1d(prev_dim, x, 1, bias=hidden_use_bias)
            else:
                layer = nn.Linear(prev_dim, x, bias=hidden_use_bias)
            layers.append(layer)
            if norm:
                layers.append(norm(x))
            layers.append(activation())

            if dropout is not None:
                layers.append(nn.Dropout(p=dropout[idx]))
            prev_dim = x
        if use_conv:
            layer = nn.Conv1d(prev_dim, output_dim, 1, bias=output_use_bias)
        else:
            layer = nn.Linear(prev_dim, output_dim, bias=output_use_bias)
        layers.append(layer)
        if output_use_norm:
            layers.append(norm(output_dim))
        if output_use_activation:
            layers.append(activation())

        self.layers = nn.Sequential(*layers)

        if weight_init_name is not None:
            self.do_weight_init(weight_init_name)

    def do_weight_init(self, weight_init_name: Optional[str]) -> None:
        func = WEIGHT_INIT_DICT[weight_init_name]
        for _, param in self.named_parameters():
            if param.dim() > 1:
                func(param)

    def forward(
        self, x: Float[Tensor, "b ... input_dim"]
    ) -> Float[Tensor, "b ... output_dim"]:
        return self.layers(x)


def get_clones(module: nn.Module, N: int) -> nn.ModuleList:
    """N independent deep copies of module.

    Where: builds the copies of one transformer layer that make up the encoder
    and decoder stacks. Independent copies, because each layer gets its own
    weights; sharing one module N times would be a different, much smaller
    model.
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
