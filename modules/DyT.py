import torch
from torch import nn


class DyT(nn.Module):
    def __init__(self, alpha_init_value=1, weight_init_value=6):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(1) * weight_init_value)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        return x * self.weight + self.bias
