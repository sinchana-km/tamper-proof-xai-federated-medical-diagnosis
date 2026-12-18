import time
import numpy as np
import shap
import torch


def explain_tabular_features(model, image_tensor: torch.Tensor, text_emb: torch.Tensor, background_tab: np.ndarray, sample_tab: np.ndarray):
    """Computes SHAP feature attributions for structured clinical/tabular inputs."""
    start = time.perf_counter()
    model.eval()

    def predict_fn(tab_np: np.ndarray) -> np.ndarray:
        tab_t = torch.tensor(tab_np, dtype=torch.float32)
        b = tab_t.size(0)
        with torch.no_grad():
            logits = model(
                image_tensor.expand(b, -1, -1, -1),
                text_emb.expand(b, -1),
                tab_t,
            )
            return torch.softmax(logits, dim=1).numpy()

    explainer = shap.KernelExplainer(predict_fn, background_tab)
    shap_values = explainer.shap_values(sample_tab, nsamples=50)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return shap_values, elapsed_ms
