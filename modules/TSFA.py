import torch
import torch.nn.functional as F
from torch import nn


def build_local_static_incidence(H, W, patch_size=3, stride=1,
                                 device="cpu", normalize=False):
    assert patch_size % 2 == 1
    pad = patch_size // 2
    N = H * W
    centers = []
    for r in range(0, H, stride):
        for c in range(0, W, stride):
            centers.append((r, c))
    H_static = torch.zeros((N, len(centers)), device=device)

    def idx(r, c):
        return r * W + c

    for edge, (r, c) in enumerate(centers):
        r0, r1 = max(0, r - pad), min(H - 1, r + pad)
        c0, c1 = max(0, c - pad), min(W - 1, c + pad)
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                H_static[idx(rr, cc), edge] = 1.0

    if normalize:
        edge_sizes = H_static.sum(dim=0, keepdim=True)
        edge_sizes[edge_sizes == 0] = 1.0
        H_static = H_static / edge_sizes
    return H_static


class DIAHConv(nn.Module):
    def __init__(self, in_ch, out_ch, use_edge_weight=True, residual=True,
                 residual_proj=True, use_bn=True, act=F.relu):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.linear = nn.Linear(in_ch, out_ch, bias=False)
        self.use_edge_weight = use_edge_weight
        self.global_edge_scale = nn.Parameter(torch.tensor(1.0))
        self.residual = residual
        self.residual_proj = residual_proj
        if residual and in_ch != out_ch and residual_proj:
            self.res_proj = nn.Linear(in_ch, out_ch, bias=False)
        else:
            self.res_proj = None
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm1d(out_ch)
        self.act = act
        self.eps = 1e-12

    def compute_degree_terms(self, H):
        Dv = H.sum(dim=2) + self.eps
        De = H.sum(dim=1) + self.eps
        Dv_inv_sqrt = 1.0 / torch.sqrt(Dv)
        De_inv = 1.0 / De
        return Dv_inv_sqrt, De_inv

    def forward(self, X, H, dv_inv_sqrt=None, de_inv=None):
        B, N, _ = H.shape
        if dv_inv_sqrt is None or de_inv is None:
            dv_inv_sqrt, de_inv = self.compute_degree_terms(H)

        if self.use_edge_weight:
            H_weighted = H * self.global_edge_scale
        else:
            H_weighted = H

        H_De_inv = H_weighted * de_inv.unsqueeze(1)
        P = torch.bmm(H_De_inv, H_weighted.transpose(1, 2))
        P = P * dv_inv_sqrt.unsqueeze(2) * dv_inv_sqrt.unsqueeze(1)
        out = self.linear(torch.bmm(P, X))

        if self.use_bn:
            out = self.bn(out.view(B * N, -1)).view(B, N, -1)
        if self.residual:
            if self.in_ch == self.out_ch:
                residual = X
            elif self.res_proj is not None:
                residual = self.res_proj(X)
            else:
                residual = None
            if residual is not None:
                out = out + residual
        if self.act is not None:
            out = self.act(out)
        return out


class TSFA(nn.Module):
    def __init__(self, in_ch, hidden_chs=[64, 128], H=15, W=15, M_d=16,
                 patch_size=3, topk=8, act=F.gelu, coord_influence=True,
                 use_edge_weight=True, residual=True, use_bn=True,
                 device="cuda"):
        super().__init__()
        self.H = H
        self.W = W
        self.N = H * W
        self.M_d = M_d
        self.topk = topk
        self.coord_influence = coord_influence
        self.device = device
        self.register_buffer(
            "H_static",
            build_local_static_incidence(
                H, W, patch_size, stride=2, device=device
            ),
        )
        self.alpha_static = nn.Parameter(torch.tensor(1.0))
        self.alpha_dynamic = nn.Parameter(torch.tensor(1.0))
        extra = 2 if coord_influence else 0
        proj_in = in_ch + extra
        self.proj_q = nn.Linear(proj_in, proj_in)
        self.proj_k = nn.Linear(proj_in, proj_in)

        layers = []
        in_dim = proj_in
        for out_dim in hidden_chs:
            layers.append(
                DIAHConv(
                    in_dim,
                    out_dim,
                    use_edge_weight=use_edge_weight,
                    residual=False,
                    residual_proj=False,
                    use_bn=False,
                    act=act,
                )
            )
            in_dim = out_dim
        self.layers = nn.ModuleList(layers)

        self.global_residual = residual
        final_out_ch = hidden_chs[-1]
        if residual and in_ch != final_out_ch:
            self.input_proj = nn.Conv2d(
                in_ch, final_out_ch, kernel_size=1, bias=False
            )
        else:
            self.input_proj = None
        self.use_bn2d = use_bn
        if use_bn:
            self.bn2d = nn.BatchNorm2d(final_out_ch)

    def _prepare_nodes(self, x, coords=None):
        B, C, H, W = x.shape
        N = H * W
        x_nodes = x.view(B, C, N).permute(0, 2, 1)
        if self.coord_influence and coords is not None:
            if coords.shape[0] != B:
                coords = coords[0:1].repeat(B, 1, 1, 1)
            coords_nodes = coords.reshape(B, 2, N).permute(0, 2, 1)
            x_nodes = torch.cat([x_nodes, coords_nodes], dim=-1)
        return x_nodes

    def _build_dynamic_incidence(self, X_nodes):
        B, N, C = X_nodes.shape
        M_d = getattr(self, "M_d", self.N)
        device = X_nodes.device
        K = self.proj_k(X_nodes)
        Q = self.proj_q(X_nodes)
        A_sim = torch.bmm(Q, K.transpose(1, 2)) / (C ** 0.5)
        A_weight = F.softmax(A_sim, dim=-1)
        if self.topk and self.topk < M_d:
            _, indices = torch.topk(A_weight, self.topk, dim=-1)
            mask = torch.zeros_like(A_weight)
            batch_indices = torch.arange(device=device, end=B)
            batch_indices = batch_indices.view(B, 1, 1).expand(
                -1, N, self.topk
            )
            node_indices = torch.arange(device=device, end=N)
            node_indices = node_indices.view(1, N, 1).expand(
                B, -1, self.topk
            )
            mask[batch_indices, node_indices, indices] = 1.0
            A_weight = A_weight * mask
            A_weight = A_weight / (
                A_weight.sum(dim=-1, keepdim=True) + 1e-8
            )
        return A_weight

    def forward(self, x, coords=None):
        B, _, H, W = x.shape
        assert H == self.H and W == self.W
        X_nodes = self._prepare_nodes(x, coords)
        H_static = self.H_static.unsqueeze(0).expand(B, -1, -1)
        H_dyn = self._build_dynamic_incidence(X_nodes)
        H_total = torch.cat(
            [
                self.alpha_static * H_static,
                self.alpha_dynamic * H_dyn,
            ],
            dim=-1,
        )
        dv_inv_sqrt, de_inv = self.layers[0].compute_degree_terms(H_total)
        out = X_nodes
        for layer in self.layers:
            out = layer(
                out,
                H_total,
                dv_inv_sqrt=dv_inv_sqrt,
                de_inv=de_inv,
            )

        final_channels = out.size(-1)
        out_img = out.permute(0, 2, 1).contiguous().view(
            B, final_channels, H, W
        )
        if self.global_residual:
            x_proj = self.input_proj(x) if self.input_proj is not None else x
            out_img = out_img + x_proj
        if self.use_bn2d:
            out_img = self.bn2d(out_img)
        return out_img
