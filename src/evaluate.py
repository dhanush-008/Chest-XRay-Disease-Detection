import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "/kaggle/input/datasets/dhan008/hybrid-best/hybrid_best.pth"

NUM_CLASSES = 7
BATCH_SIZE = 16

LABELS = [
"Atelectasis",
"Cardiomegaly",
"Effusion",
"Infiltration",
"Mass",
"Nodule",
"Pneumonia"
]

print("Loading model...")

model = HybridCNNTransformer(NUM_CLASSES).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("Model loaded")

val_ds = ChestXrayDataset(
    "val.csv",
    IMG_ROOT,
    augment=False
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

def predict_tta_logits(x):

    logits = []

    # original
    logits.append(model(x))

    # horizontal flip
    logits.append(model(torch.flip(x, [3])))

    # rotation
    logits.append(model(torch.rot90(x, 1, [2,3])))

    logits = torch.stack(logits).mean(0)

    preds = torch.sigmoid(logits)

    return preds
yt = []
yp = []

with torch.no_grad():

    for x,y in val_dl:

        x = x.to(DEVICE)

        preds = predict_tta_logits(x)

        yt.append(y.numpy())
        yp.append(preds.cpu().numpy())

yt = np.vstack(yt)
yp = np.vstack(yp)

print("\nAUROC per class:\n")

aucs = []

for i,name in enumerate(LABELS):

    if len(np.unique(yt[:,i])) < 2:

        print(name,"skipped")
        continue

    auc = roc_auc_score(yt[:,i],yp[:,i])

    aucs.append(auc)

    print(name,":",round(auc,4))

macro_auc = np.mean(aucs)

macro_f1 = f1_score(yt, yp>0.5, average="macro")

print("\nMacro AUROC:",round(macro_auc,4))
print("Macro F1:",round(macro_f1,4))

from sklearn.metrics import roc_auc_score

micro_auc = roc_auc_score(yt, yp, average="micro")
micro_f1 = f1_score(yt, yp > 0.5, average="micro")
print("Micro AUROC:", round(micro_auc,4))
print("Micro F1:", round(micro_f1, 4))