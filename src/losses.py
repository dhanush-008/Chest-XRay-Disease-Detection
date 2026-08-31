import torch
import torch.nn as nn

class AsymmetricLoss(nn.Module):

    def __init__(self,gamma_neg=4,gamma_pos=1):

        super().__init__()

        self.gn = gamma_neg
        self.gp = gamma_pos

    def forward(self,logits,targets):

        prob = torch.sigmoid(logits)

        pos = targets * torch.log(prob+1e-8)
        neg = (1-targets) * torch.log(1-prob+1e-8)

        loss = -((1-prob)**self.gp * pos +
                 prob**self.gn * neg)

        return loss.mean()