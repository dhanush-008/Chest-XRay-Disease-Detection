import os, random, cv2, torch, numpy as np
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from model import HybridCNNTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
b
IMG_DIR = "data/images/images_001/images"
MODEL_PATH = "hybrid_best.pth"
SAVE_DIR = "outputs/xai"
NUM_CLASSES = 7

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- Pick valid image ----------------
images = [f for f in os.listdir(IMG_DIR) if f.endswith(".png")]
assert len(images) > 0, "❌ No images found"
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
    raise RuntimeError("❌ Image could not be loaded")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224,224))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485]*3, [0.229]*3)
])

input_tensor = transform(img).unsqueeze(0).to(DEVICE)

# ---------------- Grad-CAM ----------------
target_layer = model.cnn.blocks[-1]

cam = GradCAM(model=model, target_layers=[target_layer])
grayscale_cam = cam(input_tensor=input_tensor)[0]

cam_image = show_cam_on_image(
    img.astype(np.float32)/255.0,
    grayscale_cam,
    use_rgb=True
)

cv2.imwrite(
    os.path.join(SAVE_DIR, "gradcam.png"),
    cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
)

print("✅ Grad-CAM saved → outputs/xai/gradcam.png")
