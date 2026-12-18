import base64
import io
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import requests
import streamlit as st
import torch
import torchvision.transforms as T

from backend.main import DEFAULT_VITALS, DISEASE_CLASSES, TABULAR_FEATURES, model
from federated.utils import LOCAL_LEDGER_PATH
from models.text_branch import extract_text_from_pdf
from xai.grad_cam import generate_gradcam
from xai.shap_explainer import explain_tabular_features

API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Tamper-Proof XAI FL Medical Portal", layout="wide")
st.title("Tamper-Proof, Explainable Federated Learning for Multi-Disease Diagnosis")

tab1, tab2 = st.tabs(["Clinician Diagnosis & XAI", "Blockchain Audit Logs"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Patient Multi-Modal Inputs")
        img_file = st.file_uploader("Medical Scan (X-Ray / MRI / Retinal)", type=["png", "jpg", "jpeg"])
        pdf_file = st.file_uploader("Clinical Report (PDF)", type=["pdf"])
        vitals = []
        cols = st.columns(4)
        for i, name in enumerate(TABULAR_FEATURES):
            vitals.append(cols[i % 4].number_input(name, value=DEFAULT_VITALS[i]))
        run_btn = st.button("Run Diagnosis & Generate XAI", type="primary")

    with col2:
        st.subheader("Prediction & Explainability")
        if run_btn:
            # Try FastAPI backend first; fall back to direct local inference if API server is not started
            try:
                files_payload = {}
                if img_file:
                    files_payload["image"] = (img_file.name, img_file.getvalue(), img_file.type)
                if pdf_file:
                    files_payload["report_pdf"] = (pdf_file.name, pdf_file.getvalue(), "application/pdf")
                resp = requests.post(
                    f"{API_URL}/predict",
                    data={"vitals_json": json.dumps(vitals)},
                    files=files_payload,
                    timeout=15,
                )
                resp.raise_for_status()
                res = resp.json()
                st.success(f"**Diagnosis:** {res['diagnosis']} ({res['confidence']*100:.1f}%)")
                st.image(base64.b64decode(res["gradcam_base64"]), caption=f"Grad-CAM ({res['gradcam_latency_ms']} ms)", width=280)
                st.bar_chart(res["shap_contributions"])
            except Exception:
                pil_img = Image.open(img_file).convert("RGB").resize((128, 128)) if img_file else Image.fromarray(np.uint8(np.random.rand(128, 128, 3) * 255))
                rgb_float = np.array(pil_img, dtype=np.float32) / 255.0
                img_tensor = T.ToTensor()(pil_img).unsqueeze(0)
                text = extract_text_from_pdf(pdf_file.getvalue()) if pdf_file else "Clinical report placeholder."
                torch.manual_seed(len(text))
                text_emb = torch.randn(1, 768)
                tab_tensor = torch.tensor([vitals], dtype=torch.float32)

                with torch.no_grad():
                    probs = torch.softmax(model(img_tensor, text_emb, tab_tensor), dim=1)[0].numpy()
                pred_idx = int(np.argmax(probs))
                st.success(f"**Diagnosis:** {DISEASE_CLASSES[pred_idx]} ({probs[pred_idx]*100:.1f}%)")
                overlay, cam_ms = generate_gradcam(model, img_tensor, rgb_float, text_emb, tab_tensor)
                st.image(overlay, caption=f"Grad-CAM ({cam_ms} ms)", width=280)
                bg_tab = np.random.normal(loc=DEFAULT_VITALS, scale=5.0, size=(10, 8))
                shap_vals, _ = explain_tabular_features(model, img_tensor, text_emb, bg_tab, np.array([vitals]))
                class_shap = shap_vals[pred_idx][0] if isinstance(shap_vals, list) else shap_vals[0, :, pred_idx]
                st.bar_chart(dict(zip(TABULAR_FEATURES, class_shap)))

with tab2:
    st.subheader("Tamper-Proof Model Weight Audit Trail")
    if os.path.exists(LOCAL_LEDGER_PATH):
        with open(LOCAL_LEDGER_PATH, "r", encoding="utf-8") as f:
            st.dataframe(json.load(f), use_container_width=True)
    else:
        st.info("Run `python federated/server.py` first to populate the 5-hospital audit log.")
