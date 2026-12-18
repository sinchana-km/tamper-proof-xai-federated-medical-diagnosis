import torch
import torch.nn as nn
import torchvision.models as models


class ImageBranch(nn.Module):
    """Medical imaging feature extractor supporting DenseNet-121 or ResNet-50."""

    def __init__(self, backbone: str = "densenet121", out_dim: int = 256):
        super().__init__()
        if backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.target_layer = net.layer4[-1]
        else:
            net = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
            in_features = net.classifier.in_features
            net.classifier = nn.Identity()
            self.target_layer = net.features[-1]

        self.backbone = net
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.proj(features)
