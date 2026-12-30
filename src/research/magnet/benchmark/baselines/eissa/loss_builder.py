import torch
import torch.nn.functional as F


def make_criterion(p):
    def Criterion(inp, targ):
        return (F.l1_loss(inp, targ, reduction="none") + (torch.log2((inp - targ) ** 2 + 1) ** p)).mean()
    return Criterion
