import time
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class _ImageBranchWrapper(torch.nn.Module):
    def __init__(self, fusion_model, text_emb: torch.Tensor, tabular: torch.Tensor):
        super().__init__()
        self.model = fusion_model
        self.text_emb = text_emb
        self.tabular = tabular

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        b = img.size(0)
        return self.model(
            img,
            self.text_emb.expand(b, -1),
            self.tabular.expand(b, -1),
        )


def generate_gradcam(model, image_tensor: torch.Tensor, rgb_img_float: np.ndarray, text_emb: torch.Tensor, tabular: torch.Tensor):
    """Generates a Grad-CAM heatmap overlay for the imaging backbone."""
    start = time.perf_counter()
    wrapper = _ImageBranchWrapper(model, text_emb, tabular)
    cam = GradCAM(model=wrapper, target_layers=[model.image_branch.target_layer])
    grayscale_cam = cam(input_tensor=image_tensor)[0, :]
    overlay = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return overlay, elapsed_ms
