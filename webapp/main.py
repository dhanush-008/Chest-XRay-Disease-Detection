"""
PULMO·SCAN — FastAPI backend
Run from workspace root:
    uvicorn webapp.main:app --reload
"""

import sys
import io
import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from transformers import pipeline as hf_pipeline

# ── Path setup ────────────────────────────────────────────────────────────────
# Add workspace root to sys.path so `from src.model import ...` works
WORKSPACE_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.model import HybridCNNTransformer  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────
LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
]
MODEL_PATH = WORKSPACE_ROOT / "hybrid_best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pulmoscan")

# ── App state ─────────────────────────────────────────────────────────────────
app_state: dict = {}


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading HybridCNNTransformer …")
    model = HybridCNNTransformer(7).to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    app_state["model"] = model
    logger.info("Model loaded on %s", DEVICE)

    logger.info("Loading Flan-T5-base …")
    llm = hf_pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=0 if torch.cuda.is_available() else -1,
    )
    app_state["llm"] = llm
    logger.info("LLM ready")

    yield

    app_state.clear()


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="PULMO·SCAN", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"

# Serve React build assets
app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")


@app.get("/favicon.svg")
async def favicon():
    return FileResponse(str(STATIC_DIR / "favicon.svg"))


# ── Helper functions ──────────────────────────────────────────────────────────

def segment_lungs(img_rgb: np.ndarray) -> np.ndarray:
    """Otsu-threshold lung segmentation on an RGB uint8 image."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_regions(cam: np.ndarray) -> list[str]:
    """Return the lung quadrant names for the top-2 GradCAM activations."""
    h, w = cam.shape
    flat = cam.flatten()
    idx = np.argsort(flat)[::-1][:2]
    regions = []
    for i in idx:
        y, x = np.unravel_index(i, cam.shape)
        if y < h / 2 and x < w / 2:
            regions.append("upper left lung")
        elif y < h / 2 and x >= w / 2:
            regions.append("upper right lung")
        elif y >= h / 2 and x < w / 2:
            regions.append("lower left lung")
        else:
            regions.append("lower right lung")
    return list(set(regions))


def threat_level(prob: float) -> tuple[str, str]:
    if prob > 0.75:
        return "HIGH", "Immediate medical consultation recommended."
    elif prob > 0.5:
        return "MODERATE", "Consult a physician for further evaluation."
    elif prob > 0.3:
        return "LOW", "Monitor symptoms and consider medical advice."
    else:
        return "MINIMAL", "No immediate abnormality detected."


def generate_reasoning(llm, disease: str, prob: float, regions: list[str]) -> str:
    prompt = (
        f"A chest X-ray AI predicted {disease} with probability {prob:.2f}. "
        f"GradCAM indicates attention in {regions}. "
        f"Explain briefly why abnormalities in these lung regions could indicate this disease."
    )
    output = llm(prompt, max_length=120)
    return output[0]["generated_text"]


def encode_image_b64(img_bgr: np.ndarray) -> str:
    """Encode a BGR uint8 numpy array to a base64 PNG string."""
    success, buf = cv2.imencode(".png", img_bgr)
    if not success:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf).decode()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # ── 1. Read & decode image ────────────────────────────────────────────────
    try:
        raw = await file.read()
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {exc}")

    # ── 2. Pre-process ────────────────────────────────────────────────────────
    img_tensor = TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)

    # ── 3. Model inference ────────────────────────────────────────────────────
    model = app_state["model"]
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    # ── 4. GradCAM ────────────────────────────────────────────────────────────
    target_layer = model.cnn.conv_head
    cam_obj = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam_obj(input_tensor=img_tensor)[0]  # (H, W) float32

    # ── 5. Lung segmentation ──────────────────────────────────────────────────
    img_resized = np.array(pil_img.resize((224, 224)))   # uint8 RGB
    mask = segment_lungs(img_resized)                    # uint8 grayscale

    # ── 6. Mask GradCAM ───────────────────────────────────────────────────────
    grayscale_cam_masked = grayscale_cam * (mask / 255.0)

    # ── 7. Detect activated regions ───────────────────────────────────────────
    regions = detect_regions(grayscale_cam_masked)

    # ── 8. Build GradCAM overlay image ───────────────────────────────────────
    img_float = img_resized / 255.0
    cam_rgb = show_cam_on_image(img_float, grayscale_cam_masked)  # uint8 RGB
    cam_bgr = cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR)
    gradcam_b64 = encode_image_b64(cam_bgr)

    # ── 9. Encode mask ────────────────────────────────────────────────────────
    mask_b64 = encode_image_b64(mask)

    # ── 10. Build predictions (all 7, sorted desc) ────────────────────────────
    llm = app_state["llm"]
    sorted_idx = np.argsort(probs)[::-1]
    predictions = []

    for rank, i in enumerate(sorted_idx):
        label = LABELS[i]
        prob = float(probs[i])
        risk_key, advice = threat_level(prob)

        # LLM reasoning only for top 3
        reasoning = ""
        if rank < 3:
            try:
                reasoning = generate_reasoning(llm, label, prob, regions)
            except Exception as exc:
                logger.warning("LLM reasoning failed for %s: %s", label, exc)
                reasoning = "Reasoning unavailable."

        predictions.append({
            "label": label,
            "prob": round(prob, 4),
            "risk": risk_key,
            "advice": advice,
            "reasoning": reasoning,
        })

    return {
        "predictions": predictions,
        "gradcam_b64": gradcam_b64,
        "mask_b64": mask_b64,
        "regions": regions,
    }
