import torch
import torch.nn as nn
from models.image_branch import ImageBranch
from models.text_branch import TextBranch


class MultiModalFusionNet(nn.Module):
    """Late-fusion multi-disease diagnostic network combining Image, Clinical Text, and Tabular branches."""

    def __init__(self, num_tabular_features: int = 8, num_classes: int = 4, backbone: str = "densenet121"):
        super().__init__()
        self.image_branch = ImageBranch(backbone=backbone, out_dim=256)
        self.text_branch = TextBranch(in_dim=768, out_dim=128, load_bert=False)
        self.tabular_branch = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        # 256 + 128 + 64 = 448 fused feature vector
        self.classifier = nn.Sequential(
            nn.Linear(448, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, image: torch.Tensor, text_emb: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        img_vec = self.image_branch(image)
        txt_vec = self.text_branch(text_emb)
        tab_vec = self.tabular_branch(tabular)
        fused = torch.cat([img_vec, txt_vec, tab_vec], dim=1)
        return self.classifier(fused)
