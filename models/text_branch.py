import io
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extracts digital text from PDF reports, falling back to Tesseract OCR for scanned pages."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text = []
    for page in doc:
        text = page.get_text("text").strip()
        if len(text) > 20:
            pages_text.append(text)
        else:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            pages_text.append(pytesseract.image_to_string(img).strip())
    return "\n".join(pages_text)


class TextBranch(nn.Module):
    """Projects 768-d Bio_ClinicalBERT embeddings into the shared multi-modal latent space."""

    def __init__(self, in_dim: int = 768, out_dim: int = 128, load_bert: bool = False):
        super().__init__()
        self.load_bert = load_bert
        if load_bert:
            self.tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
            self.bert = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
            for param in self.bert.parameters():
                param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def encode_raw_text(self, texts: list[str], device: str = "cpu") -> torch.Tensor:
        if not self.load_bert:
            raise RuntimeError("Initialize TextBranch with load_bert=True to encode raw strings.")
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = self.bert(**inputs)
        return outputs.last_hidden_state[:, 0, :]

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        return self.proj(text_emb)
