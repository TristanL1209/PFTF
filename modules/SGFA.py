import torch
from torch import nn


class DepthwiseConv(nn.Module):
    def __init__(self, dim, kernel_size, stride, padding):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size, stride, padding, groups=dim
        )

    def forward(self, x: torch.Tensor):
        x = x.permute(0, 3, 1, 2)
        x = self.dwconv(x)
        return x.permute(0, 2, 3, 1)


class SGFA(nn.Module):
    def __init__(self, embed_dim, num_heads, value_factor=1):
        super().__init__()
        self.factor = value_factor
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim * self.factor // num_heads
        self.key_dim = self.embed_dim // num_heads
        self.scaling = self.key_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim * self.factor, bias=True)
        self.f_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.lepe = DepthwiseConv(embed_dim, 5, 1, 2)
        self.out_proj = nn.Linear(
            embed_dim * self.factor, embed_dim, bias=True
        )
        self.layerNorm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Linear(embed_dim, embed_dim)
        self.reset_parameters()

    def forward(self, a: torch.Tensor, b: torch.Tensor):
        B, _, H, W = a.shape
        assert a.shape == b.shape
        a = a.permute(0, 2, 3, 1).contiguous()
        b = b.permute(0, 2, 3, 1).contiguous()
        q = self.q_proj(a)
        k = self.k_proj(a)
        v = self.v_proj(a)
        f = self.f_proj(b)
        lepe = self.lepe(v)
        q = q.view(B, H * W, self.num_heads, -1).transpose(1, 2) * self.scaling
        k = k.view(B, H * W, self.num_heads, -1).transpose(1, 2) * self.scaling
        v = v.view(B, H * W, self.num_heads, -1).transpose(1, 2)
        f = f.view(B, H * W, self.num_heads, -1).transpose(1, 2)
        guidance = torch.sigmoid(torch.matmul(f, f.transpose(-1, -2)))
        score = torch.matmul(q, k.transpose(-1, -2)) * guidance
        attention = torch.softmax(score, dim=-1)
        out = torch.matmul(attention, v)
        out = out.transpose(1, 2).reshape(B, H, W, -1)
        out = self.out_proj(out + lepe)
        out = self.mlp(self.layerNorm(out)) + out
        return out.permute(0, 3, 1, 2).contiguous()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.q_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.k_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.v_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.f_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.0)
