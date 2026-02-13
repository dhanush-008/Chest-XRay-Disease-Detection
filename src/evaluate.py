import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score

from dataset import ChestXrayDataset
from model import HybridCNNTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_ROOT = "data/images/images_001/images"
VAL_CSV = "data/val.csv"
MODEL_PATH = "hybrid_best.pth"

NUM_CLASSES = 7
BATCH_SIZE = 8

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia"
]

def main():
    print("🔍 Loading validation dataset...")

    ds = ChestXrayDataset(
        VAL_CSV,        # csv_file
        IMG_ROOT,       # image root directory
        224,            # image size
        False           # augment
    )

    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    print("📦 Loading trained model...")
    model = HybridCNNTransformer(NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    yt, yp = [], []

    with torch.no_grad():
        for x, y in dl:
            x = x.to(DEVICE)
            preds = torch.sigmoid(model(x))

            yt.append(y.numpy())
            yp.append(preds.cpu().numpy())

    yt = np.vstack(yt)
    yp = np.vstack(yp)

    print("\n📊 AUROC per class:")
    aucs = []

    for i, name in enumerate(LABELS):
        if len(np.unique(yt[:, i])) < 2:
            print(f"{name:15s}: skipped (single class)")
            continue

        auc = roc_auc_score(yt[:, i], yp[:, i])
        aucs.append(auc)
        print(f"{name:15s}: {auc:.4f}")

    macro_auc = np.mean(aucs)
    macro_f1 = f1_score(yt, yp > 0.5, average="macro")

    print("\n✅ Macro AUROC:", round(macro_auc, 4))
    print("✅ Macro F1   :", round(macro_f1, 4))

if __name__ == "__main__":
    main()
