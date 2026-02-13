import os, csv
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import cv2
import random

class ChestXrayDataset(Dataset):
    def __init__(self, csv_file, root, img_size=224, augment=False):
        self.root = root
        self.img_size = img_size
        self.augment = augment
        self.data = []

        print("🔍 Filtering valid images...")

        with open(csv_file) as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for r in reader:
                img_path = os.path.join(self.root, r[0])
                if not os.path.exists(img_path):
                    continue

                labels = [float(x) for x in r[1:] if x != ""]
                self.data.append(
                    (r[0], torch.tensor(labels, dtype=torch.float32))
                )

        print(f"✅ Total valid samples: {len(self.data)}")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def apply_clahe(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(2.0, (8, 8))
        gray = clahe.apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        img_path = os.path.join(self.root, path)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = self.apply_clahe(img)

        if self.augment and random.random() < 0.5:
            img = cv2.flip(img, 1)

        img = self.transform(Image.fromarray(img))
        return img, label

    def __len__(self):
        return len(self.data)
