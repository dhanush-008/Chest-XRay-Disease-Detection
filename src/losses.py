import torch
import torch.nn as nn

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.eps = eps

    def forward(self, logits, targets):
        prob = torch.sigmoid(logits)
        pos_loss = targets * torch.log(prob + self.eps)
        neg_loss = (1 - targets) * torch.log(1 - prob + self.eps)

        loss = -(
            (1 - prob) ** self.gamma_pos * pos_loss +
            prob ** self.gamma_neg * neg_loss
        )
        return loss.mean()
