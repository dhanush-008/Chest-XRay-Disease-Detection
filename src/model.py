import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class HybridCNNTransformer(nn.Module):

    def __init__(self,num_classes):

        super().__init__()

        self.cnn = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0
        )

        self.tr = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=True,
            num_classes=0
        )

        dim = self.cnn.num_features + self.tr.num_features

        self.head = nn.Sequential(

            nn.Linear(dim,1024),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(1024,512),
            nn.ReLU(),

            nn.Linear(512,num_classes)
        )

    def forward(self,x):

        f1 = self.cnn(x)
        f2 = self.tr(x)

        x = torch.cat([f1,f2],dim=1)

        return self.head(x)