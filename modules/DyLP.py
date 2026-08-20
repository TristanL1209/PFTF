import torch
from torch import nn


class DyLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int,
                 enforce_ortho: bool = True, pca_matrix=None):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.enforce_ortho = enforce_ortho
        self.W = nn.Parameter(torch.empty(input_dim, output_dim))
        if pca_matrix is not None:
            with torch.no_grad():
                self.W.copy_(torch.from_numpy(pca_matrix).float())
        nn.init.orthogonal_(self.W)
        self.register_buffer("data_mean", torch.zeros(input_dim))

    def forward(self, x: torch.Tensor, return_recon: bool = False):
        if x.dim() == 4:
            B, N, H, W = x.shape
            x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, N)
        elif x.dim() == 2:
            x_reshaped = x
        else:
            raise ValueError("Input must have shape [B, N, H, W] or [B, N].")

        if self.training:
            data_mean = x_reshaped.mean(dim=0, keepdim=True)
            momentum = 0.9
            self.data_mean = (
                momentum * self.data_mean
                + (1 - momentum) * data_mean.detach()
            )
        else:
            data_mean = self.data_mean

        z = torch.matmul(x_reshaped - data_mean, self.W)
        if return_recon:
            x_recon = self.reconstruct(z)
            if x.dim() == 4:
                x_recon = x_recon.reshape(B, H, W, N).permute(0, 3, 1, 2)
                z = z.reshape(B, H, W, self.output_dim).permute(0, 3, 1, 2)
            return z, x_recon

        if x.dim() == 4:
            z = z.reshape(B, H, W, self.output_dim).permute(0, 3, 1, 2)
        return z

    def reconstruct(self, z: torch.Tensor):
        return z @ self.W.T + self.data_mean

    def orthogonal_regularizer(self):
        if not self.enforce_ortho:
            return torch.tensor(0.0, device=self.W.device)
        WTW = self.W.T @ self.W
        identity = torch.eye(self.output_dim, device=WTW.device)
        return torch.norm(WTW - identity, p="fro")
