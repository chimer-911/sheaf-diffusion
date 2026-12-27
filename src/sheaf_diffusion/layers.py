"""Orthogonal Neural Sheaf Diffusion layers and isotropic GCN baseline in pure PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sheaf_diffusion.cayley import cayley_orthogonal_map, orthogonality_error, skew_param_count


class OrthogonalSheafConv(nn.Module):
    """Single Neural Sheaf Diffusion layer with learned Cayley SO(d) restriction maps.

    Implements the discrete sheaf diffusion update (Bodnar et al., NeurIPS 2022):
        delta_e = F_{v<=e} (D_v^{-1/2} X_v) - F_{u<=e} (D_u^{-1/2} X_u)
        (Delta_F X)_u += -D_u^{-1/2} F_{u<=e}^T delta_e
        (Delta_F X)_v += +D_v^{-1/2} F_{v<=e}^T delta_e
        X^{(t+1)} = X^{(t)} - sigma(eps) * ELU(W_left (Delta_F X) W_right)

    Each edge also outputs its mean squared coboundary energy ||delta_e||^2, which quantifies
    disagreement between transported endpoint stalks (cellular sheaf obstruction energy).
    """

    def __init__(
        self,
        stalk_dim: int = 4,
        channels: int = 16,
        sheaf_hidden: int = 64,
        skew_bound: float = 2.0,
    ) -> None:
        super().__init__()
        self.d = stalk_dim
        self.f = channels
        self.n_skew = skew_param_count(stalk_dim)
        self.skew_bound = skew_bound

        self.sheaf_learner = nn.Sequential(
            nn.Linear(2 * stalk_dim * channels, sheaf_hidden),
            nn.GELU(),
            nn.Linear(sheaf_hidden, 2 * self.n_skew),
        )
        self.weight_left = nn.Parameter(torch.eye(stalk_dim) + 0.05 * torch.randn(stalk_dim, stalk_dim))
        self.weight_right = nn.Linear(channels, channels, bias=False)
        self.step_logit = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one orthogonal sheaf diffusion step.

        Args:
            x: Node stalk features of shape (N, d, f).
            edge_index: Edge list tensor of shape (2, E) with src=edge_index[0], dst=edge_index[1].

        Returns:
            x_next: Updated node stalk tensor of shape (N, d, f).
            edge_obstruction: Per-edge coboundary energy of shape (E,).
            max_orth_err: Scalar max ||F^T F - I||_inf over both endpoint maps.
        """
        n_nodes = x.shape[0]
        src, dst = edge_index[0], edge_index[1]
        x_flat = x.reshape(n_nodes, -1)
        edge_feats = torch.cat([x_flat[src], x_flat[dst]], dim=-1)

        raw_skew = torch.tanh(self.sheaf_learner(edge_feats)) * self.skew_bound
        f_u = cayley_orthogonal_map(raw_skew[:, : self.n_skew], self.d)
        f_v = cayley_orthogonal_map(raw_skew[:, self.n_skew :], self.d)

        max_orth_err = torch.maximum(orthogonality_error(f_u), orthogonality_error(f_v))

        deg = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, src, torch.ones_like(src, dtype=x.dtype))
        deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        inv_sqrt_deg = torch.rsqrt(deg.clamp(min=1.0)).view(n_nodes, 1, 1)

        x_norm = x * inv_sqrt_deg
        coboundary = torch.bmm(f_v, x_norm[dst]) - torch.bmm(f_u, x_norm[src])
        edge_obstruction = (coboundary**2).mean(dim=(1, 2))

        msg_u = -torch.bmm(f_u.transpose(-1, -2), coboundary)
        msg_v = torch.bmm(f_v.transpose(-1, -2), coboundary)

        lap_x = torch.zeros_like(x)
        lap_x.index_add_(0, src, msg_u)
        lap_x.index_add_(0, dst, msg_v)
        lap_x = lap_x * inv_sqrt_deg

        mixed = torch.einsum("ij,njf->nif", self.weight_left, lap_x)
        mixed = self.weight_right(mixed)
        x_next = x - torch.sigmoid(self.step_logit) * F.elu(mixed)
        return x_next, edge_obstruction, max_orth_err


class NeuralSheafNet(nn.Module):
    """Multi-layer Orthogonal Neural Sheaf Diffusion network for node and edge tasks."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        stalk_dim: int = 4,
        channels: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d = stalk_dim
        self.f = channels
        self.dropout = dropout
        self.lift = nn.Sequential(
            nn.Linear(in_features, stalk_dim * channels),
            nn.LayerNorm(stalk_dim * channels),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([OrthogonalSheafConv(stalk_dim, channels) for _ in range(num_layers)])
        self.node_head = nn.Linear(stalk_dim * channels, num_classes)
        self.edge_head = nn.Sequential(
            nn.Linear(2 * stalk_dim * channels + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        n_nodes = node_features.shape[0]
        x = self.lift(node_features).view(n_nodes, self.d, self.f)

        obs_list: list[torch.Tensor] = []
        max_orth = torch.tensor(0.0, device=node_features.device, dtype=node_features.dtype)
        for layer in self.layers:
            x, obs, orth = layer(x, edge_index)
            if self.dropout > 0.0 and self.training:
                x = F.dropout(x, p=self.dropout, training=True)
            obs_list.append(obs)
            max_orth = torch.maximum(max_orth, orth)

        x_flat = x.reshape(n_nodes, -1)
        node_logits = self.node_head(x_flat)

        src, dst = edge_index[0], edge_index[1]
        mean_obs = torch.stack(obs_list, dim=0).mean(dim=0)
        edge_in = torch.cat([x_flat[src], x_flat[dst], mean_obs.unsqueeze(-1)], dim=-1)
        edge_logits = self.edge_head(edge_in).squeeze(-1)

        return {
            "node_logits": node_logits,
            "edge_logits": edge_logits,
            "edge_obstruction_energy": mean_obs,
            "node_embeddings": x_flat,
            "max_orthogonality_error": max_orth,
        }


class IsotropicGCN(nn.Module):
    """Standard 2-layer symmetric-normalized Graph Convolutional Network baseline."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    @staticmethod
    def _propagate(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        src, dst = edge_index[0], edge_index[1]
        # Self-loops + undirected normalized adjacency D^{-1/2} (A + I) D^{-1/2}
        self_idx = torch.arange(n, device=h.device)
        all_src = torch.cat([src, dst, self_idx])
        all_dst = torch.cat([dst, src, self_idx])

        deg = torch.zeros(n, device=h.device, dtype=h.dtype)
        deg.scatter_add_(0, all_dst, torch.ones_like(all_dst, dtype=h.dtype))
        inv_sqrt = torch.rsqrt(deg.clamp(min=1.0))

        norm = inv_sqrt[all_src] * inv_sqrt[all_dst]
        out = torch.zeros_like(h)
        out.index_add_(0, all_dst, h[all_src] * norm.unsqueeze(-1))
        return out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.lin1(self._propagate(x, edge_index)))
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        h = F.relu(self.lin2(self._propagate(h, edge_index)))
        return self.head(h)
