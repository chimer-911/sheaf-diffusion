from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sheaf_diffusion import (
    IsotropicGCN,
    NeuralSheafNet,
    OrthogonalSheafConv,
    cayley_orthogonal_map,
    generate_heterophilic_graph,
    orthogonality_error,
)
from sheaf_diffusion.cayley import skew_param_count


@pytest.mark.parametrize("stalk_dim", [2, 3, 4, 6])
def test_cayley_produces_exact_so_d_matrices(stalk_dim: int) -> None:
    torch.manual_seed(0)
    n_skew = skew_param_count(stalk_dim)
    params = torch.randn(32, n_skew, dtype=torch.float64, requires_grad=True)
    mats = cayley_orthogonal_map(params, stalk_dim)

    assert mats.shape == (32, stalk_dim, stalk_dim)
    err = orthogonality_error(mats).item()
    assert err < 1e-12

    dets = torch.linalg.det(mats)
    assert torch.allclose(dets, torch.ones_like(dets), atol=1e-12)

    # Verify gradients flow cleanly through torch.linalg.solve
    mats.pow(2).sum().backward()
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()


def test_sheaf_conv_shapes_and_orthogonality() -> None:
    torch.manual_seed(7)
    conv = OrthogonalSheafConv(stalk_dim=4, channels=8)
    x = torch.randn(20, 4, 8)
    edge_index = torch.randint(0, 20, (2, 50))

    x_next, obs, orth_err = conv(x, edge_index)
    assert x_next.shape == x.shape
    assert obs.shape == (50,)
    assert (obs >= 0).all()
    assert orth_err.item() < 1e-5


def test_neural_sheaf_net_and_gcn_train_step() -> None:
    torch.manual_seed(42)
    g = generate_heterophilic_graph(num_nodes=120, num_classes=3, homophily=0.15, seed=42)

    sheaf = NeuralSheafNet(in_features=g.x.shape[1], num_classes=3, stalk_dim=4, channels=8, num_layers=2)
    opt = torch.optim.AdamW(sheaf.parameters(), lr=1e-2)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        out = sheaf(g.x, g.edge_index)
        loss = F.cross_entropy(out["node_logits"][g.train_mask], g.y[g.train_mask])
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]
    assert out["edge_logits"].shape == (g.edge_index.shape[1],)

    gcn = IsotropicGCN(in_features=g.x.shape[1], num_classes=3, hidden_dim=32)
    logits = gcn(g.x, g.edge_index)
    assert logits.shape == (120, 3)
