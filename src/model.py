"""
MEMBER 4 (part 1) — Model architectures.

UzbekFoodNet is our own CNN, written from scratch and trained from random
initialisation (no pretrained weights). The same class builds both the small
2-block version (Experiment E2) and the deeper 4-block version (E3/E4).

    Input 3x224x224
      Stem:  Conv3x3(s=2) -> BN -> ReLU                       -> 32x112x112
      Block: [Conv3x3 -> BN -> ReLU] x2 -> MaxPool2 -> Dropout2d (one per width)
             widths (32, 64, 128, 256) for 4 blocks           -> 256x7x7
      Head:  GlobalAvgPool -> Dropout -> Linear(256,128) -> ReLU -> Dropout -> Linear(128, 8)

Design decisions (be ready to explain them):
  * stride-2 stem: cuts compute ~4x so we can train on a laptop CPU.
  * BatchNorm: stabilises training from scratch, allows higher learning rates.
  * Global average pooling instead of Flatten: ~100x fewer head parameters
    -> much less overfitting on a small dataset.
  * Dropout2d inside blocks + Dropout in head: regularisation.
  * Kaiming init: correct variance for ReLU networks trained from scratch.

The "wide" variant (E4) uses 1.5x the channels: more capacity to separate
visually similar dishes (e.g. manti vs. samsa, lagman vs. shurpa), paired with stronger
regularisation so it does not simply overfit.

`build_model("resnet18_finetune")` is an OPTIONAL comparison that reuses
ImageNet-pretrained weights from torchvision — it is listed as "reused" in
the disclosure table and is never confused with our own model.
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, drop: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.body(x)


class UzbekFoodNet(nn.Module):
    def __init__(self, num_classes: int = 8, widths: Sequence[int] = (32, 64, 128, 256),
                 block_dropout: float = 0.1, head_dropout: float = 0.4):
        super().__init__()
        widths = list(widths)
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        blocks, in_ch = [], widths[0]
        for w in widths:
            blocks.append(ConvBlock(in_ch, w, block_dropout))
            in_ch = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(64, in_ch // 2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(head_dropout),
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout / 2),
            nn.Linear(hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        return self.classifier(self.pool(x))


# --------------------------------------------------------------------------- #
# Factory — the checkpoint stores `arch_config`, so inference rebuilds exactly
# the same network without knowing which experiment won.
# --------------------------------------------------------------------------- #
ARCHS: Dict[str, Dict] = {
    "uzbekfoodnet_2block": {"arch": "uzbekfoodnet", "widths": [32, 64],
                            "block_dropout": 0.0, "head_dropout": 0.2},
    "uzbekfoodnet_4block": {"arch": "uzbekfoodnet", "widths": [32, 64, 128, 256],
                            "block_dropout": 0.1, "head_dropout": 0.4},
    "uzbekfoodnet_4block_wide": {"arch": "uzbekfoodnet", "widths": [48, 96, 192, 384],
                                 "block_dropout": 0.15, "head_dropout": 0.5},
    "resnet18_finetune": {"arch": "resnet18", "pretrained": True},
}


def build_model(arch_config: Dict, num_classes: int = 8, load_pretrained: bool = True) -> nn.Module:
    """Build a model from a config dict (or a key of ARCHS)."""
    if isinstance(arch_config, str):
        arch_config = ARCHS[arch_config]
    arch = arch_config["arch"]
    if arch == "uzbekfoodnet":
        return UzbekFoodNet(num_classes, arch_config["widths"],
                            arch_config.get("block_dropout", 0.1),
                            arch_config.get("head_dropout", 0.4))
    if arch == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if (arch_config.get("pretrained") and
                                                     load_pretrained) else None
        m = resnet18(weights=weights)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    raise ValueError(f"Unknown arch: {arch}")


def get_gradcam_layer(model: nn.Module) -> nn.Module:
    """Last convolutional stage — used by Grad-CAM in inference.py."""
    if isinstance(model, UzbekFoodNet):
        return model.features[-1]
    if hasattr(model, "layer4"):
        return model.layer4
    raise ValueError("Unknown model type for Grad-CAM")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for key in ("uzbekfoodnet_2block", "uzbekfoodnet_4block", "uzbekfoodnet_4block_wide"):
        m = build_model(key)
        out = m(torch.randn(2, 3, 224, 224))
        print(f"{key:<22} params={count_params(m):>9,}  output={tuple(out.shape)}")
