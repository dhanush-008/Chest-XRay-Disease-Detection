import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms


class ChestXrayDataset(Dataset):

    def __init__(self, csv_file, root, augment=False):

        self.df = pd.read_csv(csv_file)
        self.root = root
        self.augment = augment

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485,0.456,0.406],
                [0.229,0.224,0.225]
            )
        ])

    def find_image(self, filename):

        for i in range(1,13):

            folder = f"images_{i:03d}/images"

            path = os.path.join(self.root, folder, filename)

            if os.path.exists(path):
                return path

        return None


    def clahe(self,img):

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        clahe = cv2.createCLAHE(2.0,(8,8))

        gray = clahe.apply(gray)

        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


    def __len__(self):

        return len(self.df)


    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        filename = row.iloc[0]

        img_path = self.find_image(filename)

        if img_path is None:

            img = np.zeros((224,224,3), dtype=np.uint8)

        else:

            img = cv2.imread(img_path)

            if img is None:
                img = np.zeros((224,224,3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(img,(224,224))

        img = self.clahe(img)

        if self.augment:

            if random.random() < 0.5:
                img = cv2.flip(img,1)

        img = self.transform(img)

        label = torch.tensor(row[1:].values.astype(float))

        return img,label