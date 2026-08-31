import torch, numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from dataset import ChestXrayDataset
from model import HybridCNNTransformer
from losses import AsymmetricLoss
import os
import cv2
import torch
import timm
import random
import numpy as np
import pandas as pd
import torch.nn as nn

from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score


from torch.cuda.amp import autocast, GradScaler
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

TRAIN_CSV = "data/train.csv"
VAL_CSV   = "data/val.csv"

IMG_ROOT = "data/images/images_001/images"  # ✅ YOUR PATH

NUM_CLASSES = 7
BATCH_SIZE = 8
EPOCHS = 6
LR = 3e-4

def evaluate(model, loader):
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.sigmoid(model(x.to(DEVICE)))
            yt.append(y.numpy())
            yp.append(p.cpu().numpy())

    yt = np.vstack(yt)
    yp = np.vstack(yp)

    aucs = []
    for i in range(NUM_CLASSES):
        if len(np.unique(yt[:, i])) > 1:
            aucs.append(roc_auc_score(yt[:, i], yp[:, i]))

    return float(np.mean(aucs))

def main():
    train_ds = ChestXrayDataset(TRAIN_CSV, IMG_ROOT, 224, True)
    val_ds   = ChestXrayDataset(VAL_CSV, IMG_ROOT, 224, False)

    train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=4)
    val_dl   = DataLoader(val_ds, BATCH_SIZE, num_workers=4)

    model = HybridCNNTransformer(NUM_CLASSES).to(DEVICE)

    loss_fn = AsymmetricLoss()
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)

    best_auc = 0

    for epoch in range(EPOCHS):
        model.train()
        for x, y in tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

        auc = evaluate(model, val_dl)
        print(f"📊 Epoch {epoch+1} AUROC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), "hybrid_best.pth")
            print("✅ Best model saved")

    print(f"🎉 Training complete | Best AUROC: {best_auc:.4f}")

if __name__ == "__main__":
    main()
