import os
import streamlit as st
import torch
import numpy as np
import cv2
import pandas as pd
from PIL import Image

from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from transformers import pipeline

from model import HybridCNNTransformer


# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="CXR·AI — Chest X-ray Diagnosis",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------
# CONSTANTS
# -----------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia"
]

RISK_CLASS = {
    "HIGH":     "risk-high",
    "MODERATE": "risk-mod",
    "LOW":      "risk-low",
    "MINIMAL":  "risk-min",
}


# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Design Tokens ──────────────────────────────────── */
:root {
    --bg:           #05090f;
    --surface:      #0b1220;
    --card:         #0f1a2e;
    --card-hover:   #132035;
    --border:       #1a2d45;
    --border-light: #243d5a;
    --accent:       #38bdf8;
    --accent-glow:  rgba(56,189,248,0.15);
    --accent2:      #34d399;
    --accent2-glow: rgba(52,211,153,0.12);
    --danger:       #f87171;
    --warn:         #fb923c;
    --caution:      #fbbf24;
    --safe:         #34d399;
    --text:         #e2eeff;
    --text-dim:     #94afc8;
    --muted:        #3d5a78;
    --font-ui:      'Inter', system-ui, sans-serif;
    --font-mono:    'JetBrains Mono', 'Fira Code', monospace;
    --radius-sm:    8px;
    --radius-md:    12px;
    --radius-lg:    18px;
    --shadow:       0 4px 24px rgba(0,0,0,0.4);
    --shadow-glow:  0 0 30px rgba(56,189,248,0.08);
}

/* ── Base ───────────────────────────────────────────── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-ui) !important;
}

/* ── Hide Streamlit chrome ──────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 1.5rem 2.5rem 3rem !important;
    max-width: 1440px !important;
}

/* ── Sidebar ────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.25rem !important;
}
.sidebar-logo {
    font-family: var(--font-mono);
    font-size: 1.3rem;
    font-weight: 600;
    color: var(--accent);
    letter-spacing: -0.5px;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.sidebar-logo span { color: var(--accent2); }
.sidebar-section {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.5rem 0 0.6rem 0;
}
.sidebar-stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.sidebar-stat-label {
    font-size: 0.75rem;
    color: var(--text-dim);
}
.sidebar-stat-value {
    font-family: var(--font-mono);
    font-size: 0.8rem;
    color: var(--accent);
    font-weight: 600;
}

/* ── Hero banner ────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #060d1a 0%, #0c1e36 50%, #071528 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 2.25rem 2.75rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow), var(--shadow-glow);
}
.hero::before {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 320px; height: 320px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.06) 0%, transparent 65%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(52,211,153,0.04) 0%, transparent 65%);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.62rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent2);
    margin-bottom: 0.6rem;
    opacity: 0.85;
}
.hero-title {
    font-family: var(--font-mono);
    font-size: 2.4rem;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -1px;
    margin: 0 0 0.35rem 0;
    line-height: 1.1;
}
.hero-title span { color: var(--accent); }
.hero-sub {
    font-size: 0.95rem;
    color: var(--text-dim);
    font-weight: 400;
    max-width: 520px;
    line-height: 1.5;
}
.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1.25rem;
}
.hero-tag {
    font-family: var(--font-mono);
    font-size: 0.62rem;
    letter-spacing: 0.8px;
    padding: 4px 12px;
    border-radius: 20px;
    text-transform: uppercase;
}
.hero-tag-blue  { background: rgba(56,189,248,0.1);  color: var(--accent);  border: 1px solid rgba(56,189,248,0.25); }
.hero-tag-green { background: rgba(52,211,153,0.1);  color: var(--accent2); border: 1px solid rgba(52,211,153,0.25); }
.hero-tag-gray  { background: rgba(148,175,200,0.08); color: var(--text-dim); border: 1px solid rgba(148,175,200,0.15); }

/* ── Section label ──────────────────────────────────── */
.section-label {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: var(--font-mono);
    font-size: 0.65rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.85rem;
}
.section-label::before {
    content: '';
    display: block;
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
    flex-shrink: 0;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border) 0%, transparent 100%);
}

/* ── Cards ──────────────────────────────────────────── */
.panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: var(--shadow);
    transition: border-color 0.2s, box-shadow 0.2s;
}
.panel:hover {
    border-color: var(--border-light);
    box-shadow: var(--shadow), 0 0 20px rgba(56,189,248,0.04);
}

/* ── Upload zone ────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-md) !important;
    transition: border-color 0.25s, background 0.25s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
    background: rgba(56,189,248,0.03) !important;
}
[data-testid="stFileUploader"] label {
    color: var(--text-dim) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
}

/* ── Empty state ────────────────────────────────────── */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: var(--muted);
    font-family: var(--font-mono);
    font-size: 0.8rem;
    letter-spacing: 0.5px;
}
.empty-state-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    opacity: 0.4;
}
.empty-state-text { opacity: 0.6; }

/* ── Risk badges ────────────────────────────────────── */
.risk-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    padding: 4px 12px;
    border-radius: var(--radius-sm);
    text-transform: uppercase;
    white-space: nowrap;
}
.risk-high   { background: rgba(248,113,113,0.1);  color: #f87171; border: 1px solid rgba(248,113,113,0.3); }
.risk-mod    { background: rgba(251,146,60,0.1);   color: #fb923c; border: 1px solid rgba(251,146,60,0.3); }
.risk-low    { background: rgba(251,191,36,0.1);   color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
.risk-min    { background: rgba(52,211,153,0.1);   color: #34d399; border: 1px solid rgba(52,211,153,0.3); }

/* ── Finding cards ──────────────────────────────────── */
.finding-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.25rem 1.5rem;
    margin-bottom: 0.85rem;
    transition: border-color 0.2s, transform 0.15s;
}
.finding-card:hover {
    border-color: var(--border-light);
    transform: translateY(-1px);
}
.finding-rank {
    font-family: var(--font-mono);
    font-size: 0.62rem;
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.finding-name {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.75rem;
    letter-spacing: -0.2px;
}
.conf-track {
    background: var(--border);
    border-radius: 3px;
    height: 5px;
    margin: 0.4rem 0 0.6rem 0;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--accent) 0%, var(--accent2) 100%);
}
.conf-label {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-dim);
    margin-bottom: 0.5rem;
}
.conf-label strong { color: var(--accent); }
.advice-row {
    font-size: 0.8rem;
    color: var(--text-dim);
    margin-top: 0.4rem;
    padding-left: 0.5rem;
    border-left: 2px solid var(--border-light);
}
.reasoning-box {
    background: rgba(56,189,248,0.04);
    border: 1px solid rgba(56,189,248,0.12);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1rem;
    font-size: 0.83rem;
    color: #8ab8d8;
    line-height: 1.65;
    margin-top: 0.85rem;
}
.reasoning-box-label {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--accent);
    opacity: 0.7;
    margin-bottom: 0.4rem;
}

/* ── Region pills ───────────────────────────────────── */
.region-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin: 0.75rem 0 1.5rem 0;
}
.region-label {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-right: 4px;
}
.region-pill {
    display: inline-block;
    background: rgba(56,189,248,0.07);
    border: 1px solid rgba(56,189,248,0.18);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 0.68rem;
    padding: 3px 11px;
    border-radius: 20px;
}

/* ── Report block ───────────────────────────────────── */
.report-block {
    background: #040810;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1.5rem 1.75rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    line-height: 1.9;
    color: #5a8aaa;
    white-space: pre-wrap;
    box-shadow: inset 0 2px 12px rgba(0,0,0,0.3);
}

/* ── Stat chips (sidebar) ───────────────────────────── */
.chip-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}
.chip {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-dim);
}
.chip strong { color: var(--accent); }

/* ── Disclaimer ─────────────────────────────────────── */
.disclaimer {
    background: rgba(248,113,113,0.04);
    border: 1px solid rgba(248,113,113,0.18);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1.2rem;
    font-size: 0.76rem;
    color: #b06070;
    margin-top: 1.5rem;
    font-family: var(--font-mono);
    line-height: 1.6;
}

/* ── Divider ────────────────────────────────────────── */
hr { border-color: var(--border) !important; margin: 1.75rem 0 !important; }

/* ── Typography overrides ───────────────────────────── */
h1, h2, h3 { font-family: var(--font-ui) !important; color: var(--text) !important; }
[data-testid="caption"] { color: var(--muted) !important; font-size: 0.72rem !important; }

/* ── Buttons ────────────────────────────────────────── */
[data-testid="stDownloadButton"] button {
    background: transparent !important;
    border: 1px solid var(--accent) !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    letter-spacing: 1px !important;
    padding: 0.5rem 1.75rem !important;
    border-radius: var(--radius-sm) !important;
    transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] button:hover {
    background: var(--accent-glow) !important;
    box-shadow: 0 0 16px rgba(56,189,248,0.15) !important;
}

/* ── Charts ─────────────────────────────────────────── */
[data-testid="stVegaLiteChart"] {
    background: var(--card) !important;
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border) !important;
    padding: 0.5rem !important;
}

/* ── Spinner ────────────────────────────────────────── */
[data-testid="stSpinner"] { color: var(--accent) !important; }

/* ── Scrollbar ──────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-light); }
</style>
""", unsafe_allow_html=True)


# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">CXR<span>·</span>AI</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">System</div>', unsafe_allow_html=True)

    device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    st.markdown(f"""
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Compute</span>
        <span class="sidebar-stat-value">{device_label}</span>
    </div>
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Model</span>
        <span class="sidebar-stat-value">CNN–Transformer</span>
    </div>
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">Classes</span>
        <span class="sidebar-stat-value">7 Pathologies</span>
    </div>
    <div class="sidebar-stat">
        <span class="sidebar-stat-label">XAI Method</span>
        <span class="sidebar-stat-value">GradCAM</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Pathologies</div>', unsafe_allow_html=True)
    for label in LABELS:
        st.markdown(f"""
        <div style="font-size:0.78rem; color:#4d7090; padding: 4px 0; border-bottom: 1px solid #1a2d45; font-family: 'JetBrains Mono', monospace;">
            · {label}
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">About</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.75rem; color:#3d5a78; line-height:1.7; font-family:'JetBrains Mono',monospace;">
        Hybrid deep learning model combining CNN feature extraction with Transformer attention for multi-label chest X-ray classification.
    </div>
    """, unsafe_allow_html=True)


# -----------------------------
# HERO HEADER
# -----------------------------

st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Clinical AI · Radiology Support</div>
    <div class="hero-title">Chest X-ray <span>Analysis</span></div>
    <div class="hero-sub">Explainable multi-label pathology detection powered by a Hybrid CNN–Transformer with GradCAM visual attribution and LLM clinical reasoning.</div>
    <div class="hero-tags">
        <span class="hero-tag hero-tag-blue">Hybrid CNN–Transformer</span>
        <span class="hero-tag hero-tag-green">GradCAM XAI</span>
        <span class="hero-tag hero-tag-gray">Flan-T5 Reasoning</span>
        <span class="hero-tag hero-tag-gray">7 Pathologies</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------
# LOAD MODEL
# -----------------------------

@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "..", "hybrid_best.pth")
    model = HybridCNNTransformer(7).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

model = load_model()


# -----------------------------
# LOAD LLM
# -----------------------------

@st.cache_resource
def load_llm():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=0 if torch.cuda.is_available() else -1
    )

llm = load_llm()


# -----------------------------
# TRANSFORMS
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# -----------------------------
# HELPERS
# -----------------------------

def segment_lungs(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_regions(cam):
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


def threat_level(prob):
    if prob > 0.75:
        return "🔴 HIGH RISK", "HIGH", "Immediate medical consultation recommended."
    elif prob > 0.5:
        return "🟠 MODERATE RISK", "MODERATE", "Consult a physician for further evaluation."
    elif prob > 0.3:
        return "🟡 LOW RISK", "LOW", "Monitor symptoms and consider medical advice."
    else:
        return "🟢 MINIMAL RISK", "MINIMAL", "No immediate abnormality detected."


def generate_reasoning(disease, prob, regions):
    prompt = f"""A chest X-ray AI predicted {disease} with probability {prob:.2f}.
GradCAM indicates attention in {regions}.
Explain briefly why abnormalities in these lung regions could indicate this disease."""
    output = llm(prompt, max_length=120)
    return output[0]["generated_text"]


def generate_report(detected, regions):
    report = "EXPLAINABLE CHEST X-RAY SCREENING REPORT\n"
    report += "=" * 50 + "\n\n"
    report += "Detected Radiological Evidence:\n"
    for d, p, risk, _ in detected:
        report += f"  • {d} — confidence {p:.2f}  ({risk})\n"
    report += f"\nModel Interpretation:\n"
    report += f"  The AI focused primarily on {regions} (via GradCAM).\n"
    report += "\nMultimodal Reasoning:\n"
    report += "  Hybrid CNN–Transformer analyzes local textures and global patterns.\n"
    report += "\n" + "=" * 50
    report += "\n⚠  Screening support only. Not a medical diagnosis."
    return report


# -----------------------------
# UPLOAD SECTION
# -----------------------------

st.markdown('<div class="section-label">Upload Chest X-ray</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drag & drop or browse — PNG, JPG, JPEG accepted",
    type=["png", "jpg", "jpeg"],
    label_visibility="visible"
)

if not uploaded:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-state-icon">🫁</div>
        <div class="empty-state-text">Upload a chest X-ray image to begin AI-assisted analysis</div>
    </div>
    """, unsafe_allow_html=True)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # ── Row 1: Input image + Confidence chart ───────────────
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="section-label">Input Radiograph</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True, caption="Uploaded chest X-ray")

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    chart = pd.DataFrame({"Disease": LABELS, "Probability": probs})

    with col2:
        st.markdown('<div class="section-label">Prediction Confidence</div>', unsafe_allow_html=True)
        st.bar_chart(
            chart.set_index("Disease"),
            color="#38bdf8",
            use_container_width=True,
            height=300
        )

    st.markdown("---")

    # ── Row 2: Segmentation + GradCAM ───────────────────────
    img_resized = np.array(image.resize((224, 224)))
    mask = segment_lungs(img_resized)

    target_layer = model.cnn.conv_head
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=img_tensor)[0]
    grayscale_cam_masked = grayscale_cam * (mask / 255)
    img_np = img_resized / 255
    cam_image = show_cam_on_image(img_np, grayscale_cam_masked)
    regions = detect_regions(grayscale_cam_masked)

    col3, col4 = st.columns([1, 1], gap="large")

    with col3:
        st.markdown('<div class="section-label">Lung Segmentation</div>', unsafe_allow_html=True)
        st.image(mask, use_container_width=True, caption="Otsu-thresholded lung mask")

    with col4:
        st.markdown('<div class="section-label">GradCAM Attention Map</div>', unsafe_allow_html=True)
        st.image(cam_image, use_container_width=True, caption="Model attention overlay")

    # Region pills
    region_pills = "".join(f'<span class="region-pill">{r}</span>' for r in regions)
    st.markdown(
        f'<div class="region-row"><span class="region-label">Activated regions</span>{region_pills}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── Row 3: Clinical Assessment ───────────────────────────
    st.markdown('<div class="section-label">AI Clinical Assessment — Top 3 Findings</div>', unsafe_allow_html=True)

    top_idx = np.argsort(probs)[::-1][:3]
    detected = []

    for rank, i in enumerate(top_idx):
        disease = LABELS[i]
        prob = probs[i]
        risk_label, risk_key, advice = threat_level(prob)
        risk_css = RISK_CLASS[risk_key]
        bar_width = int(prob * 100)

        with st.spinner(f"Generating reasoning for {disease}…"):
            explanation = generate_reasoning(disease, prob, regions)

        st.markdown(f"""
        <div class="finding-card">
            <div class="finding-rank">Finding #{rank+1}</div>
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem;">
                <div class="finding-name">{disease}</div>
                <span class="risk-badge {risk_css}">{risk_label}</span>
            </div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{bar_width}%"></div>
            </div>
            <div class="conf-label">Confidence: <strong>{prob:.2%}</strong></div>
            <div class="advice-row">{advice}</div>
            <div class="reasoning-box">
                <div class="reasoning-box-label">AI Reasoning</div>
                {explanation}
            </div>
        </div>
        """, unsafe_allow_html=True)

        detected.append((disease, prob, risk_label, advice))

    st.markdown("---")

    # ── Row 4: Report ────────────────────────────────────────
    st.markdown('<div class="section-label">Clinical AI Report</div>', unsafe_allow_html=True)

    report = generate_report(detected, regions)

    st.markdown(f'<div class="report-block">{report}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_dl, col_spacer = st.columns([1, 3])
    with col_dl:
        st.download_button(
            "⬇  Download Full Report",
            report,
            file_name="cxr_ai_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    # ── Disclaimer ───────────────────────────────────────────
    st.markdown("""
    <div class="disclaimer">
        ⚠️ &nbsp; This system is intended for <strong>screening support only</strong> and does not constitute a medical diagnosis.
        Always consult a qualified radiologist or physician for clinical decisions.
    </div>
    """, unsafe_allow_html=True)