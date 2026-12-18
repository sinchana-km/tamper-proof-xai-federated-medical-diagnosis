import base64
import io
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, File, Form, UploadFile
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from federated.utils import LOCAL_LEDGER_PATH
from models.fusion_model import MultiModalFusionNet
from models.text_branch import extract_text_from_pdf
from xai.grad_cam import generate_gradcam
from xai.shap_explainer import explain_tabular_features

app = FastAPI(title="Tamper-Proof XAI Federated Medical API")

DISEASE_CLASSES = ["Normal / Healthy", "Pneumonia / Lung Opacity", "Brain Tumor", "Diabetic Retinopathy"]
TABULAR_FEATURES = ["Age", "BMI", "Systolic BP", "Glucose", "Heart Rate", "WBC Count", "CRP", "SpO2"]
DEFAULT_VITALS = [54.0, 26.5, 132.0, 145.0, 84.0, 11.2, 4.5, 96.0]

model = MultiModalFusionNet(num_tabular_features=8, num_classes=4)
model.eval()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/audit-logs")
def get_audit_logs():
    if not os.path.exists(LOCAL_LEDGER_PATH):
        return {"logs": []}
    with open(LOCAL_LEDGER_PATH, "r", encoding="utf-8") as f:
        return {"logs": json.load(f)}


@app.post("/predict")
async def predict(
    vitals_json: str = Form(default=json.dumps(DEFAULT_VITALS)),
    image: UploadFile | None = File(default=None),
    report_pdf: UploadFile | None = File(default=None),
):
    vitals = json.loads(vitals_json)
    if image is not None:
        pil_img = Image.open(io.BytesIO(await image.read())).convert("RGB").resize((128, 128))
    else:
        pil_img = Image.fromarray(np.uint8(np.random.rand(128, 128, 3) * 255))

    rgb_float = np.array(pil_img, dtype=np.float32) / 255.0
    img_tensor = T.ToTensor()(pil_img).unsqueeze(0)

    extracted_text = "Routine clinical admission note."
    if report_pdf is not None:
        extracted_text = extract_text_from_pdf(await report_pdf.read())

    torch.manual_seed(len(extracted_text))
    text_emb = torch.randn(1, 768)
    tab_tensor = torch.tensor([vitals], dtype=torch.float32)

    with torch.no_grad():
        probs = torch.softmax(model(img_tensor, text_emb, tab_tensor), dim=1)[0].numpy()

    pred_idx = int(np.argmax(probs))
    overlay, cam_ms = generate_gradcam(model, img_tensor, rgb_float, text_emb, tab_tensor)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    bg_tab = np.random.normal(loc=DEFAULT_VITALS, scale=5.0, size=(10, 8))
    shap_vals, shap_ms = explain_tabular_features(model, img_tensor, text_emb, bg_tab, np.array([vitals]))
    class_shap = shap_vals[pred_idx][0] if isinstance(shap_vals, list) else shap_vals[0, :, pred_idx]

    return {
        "diagnosis": DISEASE_CLASSES[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": dict(zip(DISEASE_CLASSES, [round(float(p), 4) for p in probs])),
        "extracted_text": extracted_text,
        "gradcam_base64": gradcam_b64,
        "gradcam_latency_ms": cam_ms,
        "shap_contributions": dict(zip(TABULAR_FEATURES, [round(float(v), 4) for v in class_shap])),
        "shap_latency_ms": shap_ms,
    }
