import os, random, cv2, torch, numpy as np
from lime import lime_image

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

# ---------------- LIME predictor ----------------
def lime_predict(images):
    images = torch.tensor(images).permute(0,3,1,2).float() / 255.0
    images = images.to(DEVICE)
    with torch.no_grad():
        preds = torch.sigmoid(model(images)).cpu().numpy()
    return preds

explainer = lime_image.LimeImageExplainer()

explanation = explainer.explain_instance(
    img,
    lime_predict,
    top_labels=1,
    num_samples=1000
)

temp, _ = explanation.get_image_and_mask(
    explanation.top_labels[0],
    positive_only=True,
    num_features=5,
    hide_rest=False
)

lime_img = cv2.cvtColor(temp, cv2.COLOR_RGB2BGR)
cv2.imwrite(os.path.join(SAVE_DIR, "lime.png"), lime_img)

print("✅ LIME saved → outputs/xai/lime.png")
