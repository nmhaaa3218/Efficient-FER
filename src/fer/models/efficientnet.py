from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights,
    efficientnet_b2,
    EfficientNet_B2_Weights,
)


class ECA(nn.Module):
    """Efficient Channel Attention (ECA) — 1D conv over GAP, 3 params."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean(dim=(2, 3))  # (B, C)
        y = y.unsqueeze(1)  # (B, 1, C)
        y = self.conv(y)  # (B, 1, C)
        y = self.sigmoid(y)  # (B, 1, C)
        y = y.squeeze(1).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        return x * y


_VALID_STEM_INITS = ("random", "mean", "rgb_repeat")


def _adapt_stem(model: nn.Module, in_channels: int, pretrained: bool, stem_init: str) -> None:
    if stem_init not in _VALID_STEM_INITS:
        raise ValueError(f"Invalid stem_init='{stem_init}'. Must be one of {_VALID_STEM_INITS}")
    if stem_init == "rgb_repeat":
        # Keep pretrained 3-channel RGB stem intact; grayscale inputs are replicated in forward().
        return
    old_conv = model.features[0][0]  # nn.Conv2d
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    if stem_init == "mean" and pretrained and in_channels == 1:
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.data.mean(dim=1, keepdim=True))
    model.features[0][0] = new_conv


class EfficientNetB0(nn.Module):
    """1-channel EfficientNet-B0 adapted from legacy project (model.py).

    Supports stem_init in {'random', 'mean', 'rgb_repeat'}:
      - 'random': replace RGB stem with randomly initialized 1-ch Conv3x3 (default).
      - 'mean': initialize 1-ch stem by averaging pretrained RGB weights across dim=1.
      - 'rgb_repeat': keep pretrained 3-ch RGB stem and replicate grayscale input 3x.
    """

    def __init__(
        self,
        num_classes: int = 7,
        in_channels: int = 1,
        pretrained: bool = True,
        eca: bool = False,
        stem_init: str = "random",
    ):
        super().__init__()
        self.stem_init = stem_init
        self._repeat_grayscale = stem_init == "rgb_repeat" and in_channels == 1
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights)

        _adapt_stem(self.model, in_channels=in_channels, pretrained=pretrained, stem_init=stem_init)

        self.eca: nn.Module | None = ECA(k=3) if eca else None

        in_feat = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._repeat_grayscale:
            x = x.repeat(1, 3, 1, 1)
        x = self.model.features(x)
        if self.eca is not None:
            x = self.eca(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.classifier(x)
        return x


class EfficientNetB2(nn.Module):
    """1-channel EfficientNet-B2 capacity-matched baseline (~0.043 GFLOPs, 7.71 M params).

    Supports stem_init in {'random', 'mean', 'rgb_repeat'}.
    """

    def __init__(
        self,
        num_classes: int = 7,
        in_channels: int = 1,
        pretrained: bool = True,
        eca: bool = False,
        stem_init: str = "random",
    ):
        super().__init__()
        self.stem_init = stem_init
        self._repeat_grayscale = stem_init == "rgb_repeat" and in_channels == 1
        weights = EfficientNet_B2_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b2(weights=weights)

        _adapt_stem(self.model, in_channels=in_channels, pretrained=pretrained, stem_init=stem_init)

        self.eca: nn.Module | None = ECA(k=3) if eca else None

        in_feat = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._repeat_grayscale:
            x = x.repeat(1, 3, 1, 1)
        x = self.model.features(x)
        if self.eca is not None:
            x = self.eca(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.classifier(x)
        return x

