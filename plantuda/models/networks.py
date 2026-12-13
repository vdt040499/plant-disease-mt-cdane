"""Backbone, classifier and conditional discriminator.

Construction order matters. `FeatureExtractor`, `Classifier` and `CDANDisc` all
draw from the global RNG when they initialise their weights, so both arms build
them in this order: feature extractor, classifier, discriminator. `GradRevLayer`
holds no parameters and can be created anywhere.
"""

from __future__ import annotations

import torch.nn as nn
import torchvision.models as tv_models


class FeatureExtractor(nn.Module):
    """ResNet with the classification head removed. Output: 512-d (ResNet-18) or 2048-d (ResNet-50).

    Args:
        pretrained: Load ImageNet weights. Pass False when the weights are
            about to be overwritten (the teacher, and evaluation-only copies) —
            it avoids a download and, more importantly, consumes the same
            amount of RNG either way.
        backbone: ``'resnet18'`` (default, all main results) or ``'resnet50'``.
            A ResNet-50 state_dict does not load into a ResNet-18 model, so keep
            checkpoints of the two in separate folders.
    """

    _SPECS = {
        "resnet18": (tv_models.resnet18, "ResNet18_Weights", 512),
        "resnet50": (tv_models.resnet50, "ResNet50_Weights", 2048),
    }

    def __init__(self, pretrained: bool = True, backbone: str = "resnet18"):
        super().__init__()
        if backbone not in self._SPECS:
            raise ValueError(f"backbone must be one of {sorted(self._SPECS)}, got {backbone!r}")
        build, weights_name, out_dim = self._SPECS[backbone]
        weights = getattr(tv_models, weights_name).IMAGENET1K_V1 if pretrained else None
        net = build(weights=weights)
        self.net = nn.Sequential(*list(net.children())[:-1])
        self.backbone_name = backbone
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x).flatten(1)


class Classifier(nn.Module):
    """Linear label classifier: in_dim (512 for ResNet-18, 2048 for ResNet-50) -> num_classes."""

    def __init__(self, in_dim: int = 512, num_classes: int = 3):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class CDANDisc(nn.Module):
    """Conditional domain discriminator.

    Its input is the multilinear map of features and predictions, so the input
    dimension is ``in_dim * num_classes`` (512 * 3 = 1536 here), not `in_dim`.
    """

    def __init__(self, in_dim: int = 512, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * num_classes, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.net(x)
