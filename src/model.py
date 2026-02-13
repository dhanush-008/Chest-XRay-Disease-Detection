import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class HybridCNNTransformer(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.cnn = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )

        self.tr = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )

        fused_dim = self.cnn.num_features + self.tr.num_features

        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        f1 = self.cnn(x)
        f2 = self.tr(x)

        fused = torch.cat([f1, f2], dim=1)   # ✅ FIXED
        fused = F.normalize(fused, dim=1)

        return self.head(fused)
