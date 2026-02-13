import os, random, cv2, torch, numpy as np, shap
from torchvision import transforms

from model import HybridCNNTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_DIR = "data/images/images_001/images"
MODEL_PATH = "hybrid_best.pth"
SAVE_DIR = "outputs/xai"
NUM_CLASSES = 7

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- Pick image ----------------
images = [f for f in os.listdir(IMG_DIR) if f.endswith(".png")]
IMG_PATH = os.path.join(IMG_DIR, random.choice(images))
print("📷 Using image:", IMG_PATH)

# ---------------- Load model ----------------
model = HybridCNNTransformer(NUM_CLASSES).to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# ---------------- Load image ----------------
img = cv2.imread(IMG_PATH)
if img is None:
    raise RuntimeError("❌ Image load failed")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224,224))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485]*3, [0.229]*3)
])

input_tensor = transform(img).unsqueeze(0).to(DEVICE)

# ---------------- SHAP (GradientExplainer) ----------------
# background = random noise (recommended)
background = torch.randn(10, 3, 224, 224).to(DEVICE)

explainer = shap.GradientExplainer(model, background)
shap_values = explainer.shap_values(input_tensor)

# Use first class explanation
heat = np.mean(np.abs(shap_values[0][0]), axis=0)
heat = (heat - heat.min()) / (heat.max() - heat.min())
heat = cv2.resize(heat, (224,224))

heatmap = cv2.applyColorMap(
    np.uint8(255 * heat),
    cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

cv2.imwrite(os.path.join(SAVE_DIR, "shap.png"), overlay)

print("✅ SHAP (GradientExplainer) saved → outputs/xai/shap.png")
