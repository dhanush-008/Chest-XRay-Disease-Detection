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
import os
from model import HybridCNNTransformer


# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="PULMO·SCAN — Clinical AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────
# DISEASE LABELS
# ─────────────────────────────────────────

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia"
]

RISK_META = {
    "HIGH":     {"cls": "r-high",  "dot": "#ef4444", "label": "HIGH RISK"},
    "MODERATE": {"cls": "r-mod",   "dot": "#f97316", "label": "MODERATE"},
    "LOW":      {"cls": "r-low",   "dot": "#eab308", "label": "LOW RISK"},
    "MINIMAL":  {"cls": "r-min",   "dot": "#22c55e", "label": "MINIMAL"},
}

# ─────────────────────────────────────────
# STYLES
# ─────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@300;400;500&family=Instrument+Serif:ital@0;1&display=swap');

/* ══ TOKENS ══════════════════════════════════════════ */
:root {
  --ink:        #0a0c10;
  --paper:      #0d1117;
  --lift:       #111820;
  --raise:      #16202e;
  --wire:       #1e2d3d;
  --wire2:      #263545;
  --pulse:      #00e5ff;
  --pulse-dim:  rgba(0,229,255,0.12);
  --pulse-glow: rgba(0,229,255,0.06);
  --ember:      #ff6b35;
  --ember-dim:  rgba(255,107,53,0.12);
  --snow:       #ddeeff;
  --fog:        #6b8ba4;
  --ghost:      #2a3d52;
  --r-high:     #ef4444;
  --r-mod:      #f97316;
  --r-low:      #eab308;
  --r-min:      #22c55e;
  --ff-display: 'Syne', sans-serif;
  --ff-mono:    'IBM Plex Mono', monospace;
  --ff-serif:   'Instrument Serif', serif;
}

/* ══ RESET ═══════════════════════════════════════════ */
html, body, [class*="css"] {
  background: var(--ink) !important;
  color: var(--snow) !important;
  font-family: var(--ff-mono) !important;
}
*, *::before, *::after { box-sizing: border-box; }

/* ══ CHROME ══════════════════════════════════════════ */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2.5rem 4rem !important; max-width: 1500px !important; }

/* ══ SCROLLBAR ═══════════════════════════════════════ */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--ink); }
::-webkit-scrollbar-thumb { background: var(--wire2); border-radius: 2px; }

/* ══ SIDEBAR ═════════════════════════════════════════ */
[data-testid="stSidebar"] {
  background: var(--paper) !important;
  border-right: 1px solid var(--wire) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 2rem 1.5rem !important; }

.sb-wordmark {
  font-family: var(--ff-display);
  font-size: 1.5rem;
  font-weight: 800;
  letter-spacing: -1px;
  color: var(--snow);
  line-height: 1;
  margin-bottom: 0.2rem;
}
.sb-wordmark em {
  font-style: normal;
  color: var(--pulse);
}
.sb-tagline {
  font-size: 0.6rem;
  letter-spacing: 3px;
  text-transform: uppercase;
  color: var(--ghost);
  margin-bottom: 2rem;
}
.sb-rule {
  height: 1px;
  background: linear-gradient(90deg, var(--wire) 0%, transparent 100%);
  margin: 1.25rem 0;
}
.sb-cat {
  font-size: 0.55rem;
  letter-spacing: 3px;
  text-transform: uppercase;
  color: var(--ghost);
  margin: 1.5rem 0 0.6rem;
}
.sb-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.55rem 0;
  border-bottom: 1px solid var(--wire);
}
.sb-row-k { font-size: 0.72rem; color: var(--fog); }
.sb-row-v {
  font-size: 0.72rem;
  color: var(--pulse);
  font-weight: 500;
}
.sb-label {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 0.4rem 0;
  font-size: 0.72rem;
  color: var(--fog);
  border-bottom: 1px solid var(--wire);
}
.sb-label::before {
  content: '';
  width: 4px; height: 4px;
  border-radius: 50%;
  background: var(--wire2);
  flex-shrink: 0;
}
.sb-note {
  font-size: 0.65rem;
  color: var(--ghost);
  line-height: 1.7;
  margin-top: 0.5rem;
}

/* ══ TOP BAR ═════════════════════════════════════════ */
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 1.25rem 0 1rem;
  border-bottom: 1px solid var(--wire);
  margin-bottom: 2rem;
}
.topbar-left {
  display: flex;
  align-items: baseline;
  gap: 1rem;
}
.topbar-title {
  font-family: var(--ff-display);
  font-size: 1.1rem;
  font-weight: 700;
  letter-spacing: -0.3px;
  color: var(--snow);
}
.topbar-sub {
  font-size: 0.65rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--ghost);
}
.topbar-status {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.65rem;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  color: var(--r-min);
}
.topbar-status::before {
  content: '';
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--r-min);
  box-shadow: 0 0 8px var(--r-min);
  animation: blink 2s ease-in-out infinite;
}
@keyframes blink {
  0%, 100% { opacity: 1; }
  50%       { opacity: 0.3; }
}

/* ══ HERO ════════════════════════════════════════════ */
.hero {
  position: relative;
  overflow: hidden;
  background: var(--paper);
  border: 1px solid var(--wire);
  border-radius: 4px;
  padding: 3rem 3.5rem;
  margin-bottom: 2.5rem;
}
.hero-grid {
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(var(--wire) 1px, transparent 1px),
    linear-gradient(90deg, var(--wire) 1px, transparent 1px);
  background-size: 40px 40px;
  opacity: 0.25;
  pointer-events: none;
}
.hero-glow {
  position: absolute;
  top: -120px; right: -120px;
  width: 500px; height: 500px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(0,229,255,0.07) 0%, transparent 60%);
  pointer-events: none;
}
.hero-glow2 {
  position: absolute;
  bottom: -80px; left: 20%;
  width: 300px; height: 300px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(255,107,53,0.05) 0%, transparent 60%);
  pointer-events: none;
}
.hero-kicker {
  font-size: 0.6rem;
  letter-spacing: 4px;
  text-transform: uppercase;
  color: var(--pulse);
  margin-bottom: 1rem;
  position: relative;
}
.hero-h1 {
  font-family: var(--ff-display);
  font-size: clamp(2.5rem, 5vw, 4rem);
  font-weight: 800;
  letter-spacing: -2px;
  line-height: 0.95;
  color: var(--snow);
  margin-bottom: 0.5rem;
  position: relative;
}
.hero-h1 span {
  color: transparent;
  -webkit-text-stroke: 1px var(--pulse);
}
.hero-italic {
  font-family: var(--ff-serif);
  font-style: italic;
  font-size: clamp(2rem, 4vw, 3.2rem);
  color: var(--fog);
  letter-spacing: -1px;
  line-height: 1;
  margin-bottom: 1.5rem;
  position: relative;
}
.hero-desc {
  font-size: 0.82rem;
  color: var(--fog);
  line-height: 1.8;
  max-width: 480px;
  position: relative;
}
.hero-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 1.75rem;
  position: relative;
}
.chip {
  font-size: 0.6rem;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  padding: 5px 14px;
  border-radius: 2px;
}
.chip-c { background: var(--pulse-dim); color: var(--pulse); border: 1px solid rgba(0,229,255,0.2); }
.chip-e { background: var(--ember-dim); color: var(--ember); border: 1px solid rgba(255,107,53,0.2); }
.chip-g { background: rgba(107,139,164,0.1); color: var(--fog); border: 1px solid var(--wire); }

/* ══ SECTION HEADER ══════════════════════════════════ */
.sec {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 1rem;
}
.sec-num {
  font-size: 0.6rem;
  letter-spacing: 1px;
  color: var(--ghost);
  font-weight: 500;
  min-width: 24px;
}
.sec-title {
  font-family: var(--ff-display);
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--snow);
}
.sec-line {
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--wire) 0%, transparent 100%);
}

/* ══ UPLOAD ══════════════════════════════════════════ */
[data-testid="stFileUploader"] {
  background: var(--paper) !important;
  border: 1px dashed var(--wire2) !important;
  border-radius: 4px !important;
  transition: border-color 0.2s, background 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--pulse) !important;
  background: var(--pulse-glow) !important;
}
[data-testid="stFileUploader"] label {
  color: var(--fog) !important;
  font-family: var(--ff-mono) !important;
  font-size: 0.75rem !important;
}

/* ══ EMPTY STATE ═════════════════════════════════════ */
.empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 5rem 2rem;
  gap: 1rem;
}
.empty-cross {
  width: 64px; height: 64px;
  position: relative;
  opacity: 0.15;
}
.empty-cross::before, .empty-cross::after {
  content: '';
  position: absolute;
  background: var(--pulse);
  border-radius: 2px;
}
.empty-cross::before { width: 4px; height: 100%; left: 50%; transform: translateX(-50%); }
.empty-cross::after  { width: 100%; height: 4px; top: 50%; transform: translateY(-50%); }
.empty-text {
  font-size: 0.7rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--ghost);
}

/* ══ IMAGE PANEL ═════════════════════════════════════ */
.img-panel {
  background: var(--paper);
  border: 1px solid var(--wire);
  border-radius: 4px;
  overflow: hidden;
}
.img-panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.6rem 1rem;
  border-bottom: 1px solid var(--wire);
  background: var(--lift);
}
.img-panel-title {
  font-size: 0.6rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--fog);
}
.img-panel-dot {
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--pulse);
  box-shadow: 0 0 8px var(--pulse);
}
.img-panel-body { padding: 1rem; }

/* ══ CHART WRAPPER ═══════════════════════════════════ */
[data-testid="stVegaLiteChart"] {
  background: var(--paper) !important;
  border: 1px solid var(--wire) !important;
  border-radius: 4px !important;
}

/* ══ REGION PILLS ════════════════════════════════════ */
.region-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  padding: 0.75rem 0 1.5rem;
}
.region-kw {
  font-size: 0.58rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--ghost);
  margin-right: 4px;
}
.rpill {
  font-size: 0.65rem;
  letter-spacing: 0.5px;
  padding: 3px 12px;
  border-radius: 2px;
  background: var(--pulse-dim);
  color: var(--pulse);
  border: 1px solid rgba(0,229,255,0.15);
}

/* ══ FINDING CARD ════════════════════════════════════ */
.fc {
  background: var(--paper);
  border: 1px solid var(--wire);
  border-radius: 4px;
  padding: 1.5rem;
  margin-bottom: 1rem;
  position: relative;
  overflow: hidden;
  transition: border-color 0.2s, transform 0.15s;
}
.fc:hover { border-color: var(--wire2); transform: translateY(-2px); }
.fc-accent {
  position: absolute;
  left: 0; top: 0; bottom: 0;
  width: 3px;
}
.fc-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 1rem;
}
.fc-rank {
  font-size: 0.55rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: var(--ghost);
  margin-bottom: 0.25rem;
}
.fc-name {
  font-family: var(--ff-display);
  font-size: 1.3rem;
  font-weight: 700;
  letter-spacing: -0.5px;
  color: var(--snow);
}
.rbadge {
  font-size: 0.6rem;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  padding: 4px 12px;
  border-radius: 2px;
  font-weight: 600;
  white-space: nowrap;
}
.r-high { background: rgba(239,68,68,0.1);  color: #ef4444; border: 1px solid rgba(239,68,68,0.25); }
.r-mod  { background: rgba(249,115,22,0.1); color: #f97316; border: 1px solid rgba(249,115,22,0.25); }
.r-low  { background: rgba(234,179,8,0.1);  color: #eab308; border: 1px solid rgba(234,179,8,0.25); }
.r-min  { background: rgba(34,197,94,0.1);  color: #22c55e; border: 1px solid rgba(34,197,94,0.25); }

.fc-bar-track {
  height: 3px;
  background: var(--wire);
  border-radius: 2px;
  margin: 0.5rem 0 0.75rem;
  overflow: hidden;
}
.fc-bar-fill {
  height: 100%;
  border-radius: 2px;
  background: linear-gradient(90deg, var(--pulse) 0%, #00ffcc 100%);
}
.fc-conf {
  font-size: 0.68rem;
  color: var(--fog);
  margin-bottom: 0.5rem;
}
.fc-conf strong { color: var(--pulse); }
.fc-advice {
  font-size: 0.72rem;
  color: var(--fog);
  padding: 0.5rem 0.75rem;
  border-left: 2px solid var(--wire2);
  margin-bottom: 0.75rem;
}
.fc-reason {
  background: rgba(0,229,255,0.03);
  border: 1px solid rgba(0,229,255,0.08);
  border-radius: 3px;
  padding: 0.85rem 1rem;
}
.fc-reason-kw {
  font-size: 0.55rem;
  letter-spacing: 2px;
  text-transform: uppercase;
  color: rgba(0,229,255,0.4);
  margin-bottom: 0.4rem;
}
.fc-reason-text {
  font-size: 0.78rem;
  color: #7aa8c8;
  line-height: 1.7;
}

/* ══ REPORT ══════════════════════════════════════════ */
.report-wrap {
  background: #030608;
  border: 1px solid var(--wire);
  border-radius: 4px;
  padding: 2rem;
  font-size: 0.72rem;
  line-height: 2;
  color: #4a7a9b;
  white-space: pre-wrap;
  box-shadow: inset 0 0 40px rgba(0,0,0,0.5);
  position: relative;
}
.report-wrap::before {
  content: 'REPORT OUTPUT';
  position: absolute;
  top: 0.75rem; right: 1rem;
  font-size: 0.5rem;
  letter-spacing: 3px;
  color: var(--ghost);
}

/* ══ DOWNLOAD BTN ════════════════════════════════════ */
[data-testid="stDownloadButton"] button {
  background: transparent !important;
  border: 1px solid var(--pulse) !important;
  color: var(--pulse) !important;
  font-family: var(--ff-mono) !important;
  font-size: 0.65rem !important;
  letter-spacing: 2px !important;
  text-transform: uppercase !important;
  padding: 0.6rem 2rem !important;
  border-radius: 2px !important;
  transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] button:hover {
  background: var(--pulse-dim) !important;
  box-shadow: 0 0 20px rgba(0,229,255,0.1) !important;
}

/* ══ DISCLAIMER ══════════════════════════════════════ */
.disclaimer {
  background: rgba(239,68,68,0.04);
  border: 1px solid rgba(239,68,68,0.15);
  border-radius: 3px;
  padding: 0.85rem 1.25rem;
  font-size: 0.68rem;
  color: #8a4a55;
  line-height: 1.7;
  margin-top: 2rem;
}

/* ══ DIVIDER ═════════════════════════════════════════ */
hr { border-color: var(--wire) !important; margin: 2rem 0 !important; }

/* ══ CAPTION ═════════════════════════════════════════ */
[data-testid="caption"] { color: var(--ghost) !important; font-size: 0.65rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────

@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "..", "hybrid_best.pth")
    model = HybridCNNTransformer(7).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

model = load_model()

# ─────────────────────────────────────────
# LOAD LLM
# ─────────────────────────────────────────

@st.cache_resource
def load_llm():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=0 if torch.cuda.is_available() else -1
    )

llm = load_llm()

# ─────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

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
        return "HIGH",   "Immediate medical consultation recommended."
    elif prob > 0.5:
        return "MODERATE", "Consult a physician for further evaluation."
    elif prob > 0.3:
        return "LOW",    "Monitor symptoms and consider medical advice."
    else:
        return "MINIMAL", "No immediate abnormality detected."


def generate_reasoning(disease, prob, regions):
    prompt = f"""A chest X-ray AI predicted {disease} with probability {prob:.2f}.
GradCAM indicates attention in {regions}.
Explain briefly why abnormalities in these lung regions could indicate this disease."""
    output = llm(prompt, max_length=120)
    return output[0]["generated_text"]


def generate_report(detected, regions):
    report  = "PULMO·SCAN  —  EXPLAINABLE CHEST X-RAY SCREENING REPORT\n"
    report += "─" * 56 + "\n\n"
    report += "DETECTED RADIOLOGICAL EVIDENCE\n"
    for d, p, risk, _ in detected:
        report += f"  ·  {d:<18}  confidence {p:.2f}   [{risk}]\n"
    report += f"\nMODEL INTERPRETATION\n"
    report += f"  GradCAM attention focused on: {regions}\n"
    report += "\nMULTIMODAL REASONING\n"
    report += "  Hybrid CNN–Transformer analyzes local textures\n"
    report += "  and global structural patterns simultaneously.\n"
    report += "\n" + "─" * 56
    report += "\n⚠  Screening support only. Not a medical diagnosis."
    return report

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sb-wordmark">PULMO<em>·</em>SCAN</div>
    <div class="sb-tagline">Clinical AI System</div>
    <div class="sb-rule"></div>
    """, unsafe_allow_html=True)

    device_str = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    st.markdown(f"""
    <div class="sb-cat">System</div>
    <div class="sb-row"><span class="sb-row-k">Compute</span><span class="sb-row-v">{device_str}</span></div>
    <div class="sb-row"><span class="sb-row-k">Architecture</span><span class="sb-row-v">CNN–Transformer</span></div>
    <div class="sb-row"><span class="sb-row-k">XAI Method</span><span class="sb-row-v">GradCAM</span></div>
    <div class="sb-row"><span class="sb-row-k">LLM</span><span class="sb-row-v">Flan-T5</span></div>
    <div class="sb-row"><span class="sb-row-k">Input Size</span><span class="sb-row-v">224 × 224</span></div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-cat">Pathologies</div>', unsafe_allow_html=True)
    for lbl in LABELS:
        st.markdown(f'<div class="sb-label">{lbl}</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-rule" style="margin-top:1.5rem"></div>
    <div class="sb-note">
      Multi-label classification across 7 thoracic pathologies.
      GradCAM highlights anatomical regions driving each prediction.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# TOP BAR
# ─────────────────────────────────────────

st.markdown("""
<div class="topbar">
  <div class="topbar-left">
    <span class="topbar-title">Chest Radiograph Analysis</span>
    <span class="topbar-sub">Explainable AI · Multi-label Detection</span>
  </div>
  <div class="topbar-status">System Ready</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HERO
# ─────────────────────────────────────────

st.markdown("""
<div class="hero">
  <div class="hero-grid"></div>
  <div class="hero-glow"></div>
  <div class="hero-glow2"></div>
  <div class="hero-kicker">Pulmonary Screening · v2.0</div>
  <div class="hero-h1">PULMO<span>·SCAN</span></div>
  <div class="hero-italic">see what the model sees</div>
  <div class="hero-desc">
    Upload a chest radiograph. The system runs multi-label pathology detection,
    segments the lung fields, generates GradCAM attention maps, and produces
    LLM-grounded clinical reasoning — all in one pass.
  </div>
  <div class="hero-chips">
    <span class="chip chip-c">Hybrid CNN–Transformer</span>
    <span class="chip chip-c">GradCAM XAI</span>
    <span class="chip chip-e">Flan-T5 Reasoning</span>
    <span class="chip chip-g">7 Pathologies</span>
    <span class="chip chip-g">NIH ChestX-ray14</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────

st.markdown("""
<div class="sec">
  <span class="sec-num">01</span>
  <span class="sec-title">Upload Radiograph</span>
  <span class="sec-line"></span>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drag & drop or browse — PNG · JPG · JPEG",
    type=["png", "jpg", "jpeg"],
    label_visibility="visible"
)

if not uploaded:
    st.markdown("""
    <div class="empty">
      <div class="empty-cross"></div>
      <div class="empty-text">Awaiting radiograph input</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # ── 02  Image + Chart ──────────────────────────────
    st.markdown("""
    <div class="sec" style="margin-top:2rem">
      <span class="sec-num">02</span>
      <span class="sec-title">Input &amp; Predictions</span>
      <span class="sec-line"></span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("""
        <div class="img-panel">
          <div class="img-panel-header">
            <span class="img-panel-title">Input Radiograph</span>
            <span class="img-panel-dot"></span>
          </div>
          <div class="img-panel-body">
        """, unsafe_allow_html=True)
        st.image(image, use_container_width=True, caption="Uploaded chest X-ray")
        st.markdown("</div></div>", unsafe_allow_html=True)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    chart_df = pd.DataFrame({"Disease": LABELS, "Probability": probs})

    with col2:
        st.markdown("""
        <div class="sec" style="margin-bottom:0.75rem">
          <span class="sec-title" style="font-size:0.65rem">Confidence Scores</span>
          <span class="sec-line"></span>
        </div>
        """, unsafe_allow_html=True)
        st.bar_chart(
            chart_df.set_index("Disease"),
            color="#00e5ff",
            use_container_width=True,
            height=320
        )

    st.markdown("---")

    # ── 03  Segmentation + GradCAM ─────────────────────
    st.markdown("""
    <div class="sec">
      <span class="sec-num">03</span>
      <span class="sec-title">Visual Explanation</span>
      <span class="sec-line"></span>
    </div>
    """, unsafe_allow_html=True)

    img_resized = np.array(image.resize((224, 224)))
    mask = segment_lungs(img_resized)

    target_layer = model.cnn.conv_head
    cam_obj = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam_obj(input_tensor=img_tensor)[0]
    grayscale_cam_masked = grayscale_cam * (mask / 255)
    img_np = img_resized / 255
    cam_image = show_cam_on_image(img_np, grayscale_cam_masked)
    regions = detect_regions(grayscale_cam_masked)

    col3, col4 = st.columns([1, 1], gap="large")

    with col3:
        st.markdown("""
        <div class="img-panel">
          <div class="img-panel-header">
            <span class="img-panel-title">Lung Segmentation</span>
            <span class="img-panel-dot" style="background:#22c55e;box-shadow:0 0 8px #22c55e"></span>
          </div>
          <div class="img-panel-body">
        """, unsafe_allow_html=True)
        st.image(mask, use_container_width=True, caption="Otsu-thresholded lung mask")
        st.markdown("</div></div>", unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="img-panel">
          <div class="img-panel-header">
            <span class="img-panel-title">GradCAM Attention</span>
            <span class="img-panel-dot" style="background:#ff6b35;box-shadow:0 0 8px #ff6b35"></span>
          </div>
          <div class="img-panel-body">
        """, unsafe_allow_html=True)
        st.image(cam_image, use_container_width=True, caption="Model attention overlay")
        st.markdown("</div></div>", unsafe_allow_html=True)

    region_pills = "".join(f'<span class="rpill">{r}</span>' for r in regions)
    st.markdown(
        f'<div class="region-strip"><span class="region-kw">Activated regions</span>{region_pills}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── 04  Clinical Findings ──────────────────────────
    st.markdown("""
    <div class="sec">
      <span class="sec-num">04</span>
      <span class="sec-title">Clinical Assessment</span>
      <span class="sec-line"></span>
    </div>
    """, unsafe_allow_html=True)

    top_idx = np.argsort(probs)[::-1][:3]
    detected = []

    for rank, i in enumerate(top_idx):
        disease = LABELS[i]
        prob    = probs[i]
        risk_key, advice = threat_level(prob)
        meta    = RISK_META[risk_key]
        bar_w   = int(prob * 100)

        with st.spinner(f"Reasoning about {disease}…"):
            explanation = generate_reasoning(disease, prob, regions)

        st.markdown(f"""
        <div class="fc">
          <div class="fc-accent" style="background:{meta['dot']}"></div>
          <div class="fc-top">
            <div>
              <div class="fc-rank">Finding #{rank + 1}</div>
              <div class="fc-name">{disease}</div>
            </div>
            <span class="rbadge {meta['cls']}">{meta['label']}</span>
          </div>
          <div class="fc-bar-track">
            <div class="fc-bar-fill" style="width:{bar_w}%"></div>
          </div>
          <div class="fc-conf">Confidence: <strong>{prob:.2%}</strong></div>
          <div class="fc-advice">{advice}</div>
          <div class="fc-reason">
            <div class="fc-reason-kw">AI Reasoning</div>
            <div class="fc-reason-text">{explanation}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        detected.append((disease, prob, risk_key, advice))

    st.markdown("---")

    # ── 05  Report ─────────────────────────────────────
    st.markdown("""
    <div class="sec">
      <span class="sec-num">05</span>
      <span class="sec-title">Screening Report</span>
      <span class="sec-line"></span>
    </div>
    """, unsafe_allow_html=True)

    report = generate_report(detected, regions)
    st.markdown(f'<div class="report-wrap">{report}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_dl, _ = st.columns([1, 4])
    with col_dl:
        st.download_button(
            "↓  Export Report",
            report,
            file_name="pulmoscan_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("""
    <div class="disclaimer">
      ⚠ &nbsp; PULMO·SCAN is a <strong>screening support tool only</strong> and does not constitute a clinical diagnosis.
      All findings must be reviewed and confirmed by a qualified radiologist or physician.
    </div>
    """, unsafe_allow_html=True)