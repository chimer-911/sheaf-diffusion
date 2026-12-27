# sheaf-diffusion

**Orthogonal Neural Sheaf Diffusion (`SO(d)` Cayley transport)** implemented from scratch in pure PyTorch — zero `torch-geometric` dependency — with learned cellular sheaf coboundary energies, an isotropic GCN baseline, and heterophily sweep benchmarks.

Based on Bodnar et al., [*Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs*](https://arxiv.org/abs/2202.04579) (NeurIPS 2022).

## Mathematical Core

Standard Graph Convolutional Networks average neighboring node features together, which works well under **homophily** (connected nodes share classes) but degrades under **heterophily** (connected nodes differ).

`OrthogonalSheafConv` attaches a $`d`$-dimensional vector space (*stalk*) across $`f`$ channels to each node and learns per-edge Special Orthogonal transport maps $`F_{u \trianglelefteq e}, F_{v \trianglelefteq e} \in SO(d)`$ via the **Cayley transform** of a learned skew-symmetric generator $`A = U - U^\top`$:

```math
F = (I + A)^{-1}(I - A), \qquad F^\top F = I_d, \quad \det(F) = +1
```

Each layer computes the degree-normalized edge coboundary (transport mismatch) and discrete Sheaf Laplacian $`\Delta_{\mathcal{F}}`$:

```math
\delta_e = F_{v \trianglelefteq e}\tilde{X}_v - F_{u \trianglelefteq e}\tilde{X}_u, \qquad \mathcal{E}_e = \frac{1}{df}\|\delta_e\|_F^2
```

```math
X^{(t+1)} = X^{(t)} - \sigma(\epsilon)\,\mathrm{ELU}\!\left(W_1 (\Delta_{\mathcal{F}} X^{(t)}) W_2\right)
```

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import torch
from sheaf_diffusion import NeuralSheafNet, generate_heterophilic_graph

g = generate_heterophilic_graph(num_nodes=600, num_classes=4, homophily=0.10)
model = NeuralSheafNet(in_features=16, num_classes=4, stalk_dim=4, channels=16, num_layers=2)

out = model(g.x, g.edge_index)
print(out["node_logits"].shape)              # (600, 4)
print(out["edge_obstruction_energy"].shape)  # (E,)
print(out["max_orthogonality_error"].item()) # ~1e-7
```

Run the heterophily sweep CLI:

```bash
sheaf-bench --epochs 120
```

## Verified Benchmark (`RTX 5070 Laptop GPU`, `PyTorch 2.11+cu128`)

4-class contextual stochastic graph (`600` nodes, `16` features, `120` epochs, `AdamW`):

| Target Homophily | Empirical Homophily | `NeuralSheafNet` Acc | `IsotropicGCN` Acc | Margin | Max `‖FᵀF − I‖∞` | Train Time |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.0874 | **58.75%** | 49.58% | **+9.17%** | `4.77e-7` | 2.43 s |
| 0.30 | 0.2980 | **56.25%** | 47.92% | **+8.33%** | `4.77e-7` | 1.58 s |
| 0.50 | 0.4848 | 58.33% | **67.50%** | -9.17% | `5.96e-7` | 1.58 s |
| 0.85 | 0.8466 | 83.75% | **99.17%** | -15.42% | `4.77e-7` | 1.27 s |

**Takeaway:** The sweep reproduces the core theoretical trade-off cleanly—isotropic averaging dominates strongly homophilic graphs (`h = 0.85`), while learned orthogonal stalk rotations outperform GCN on strongly heterophilic regimes (`h <= 0.30`) where naive averaging smears distinct classes together.

## Testing

```bash
pytest -v
```

Verifies exact `SO(d)` orthogonality (`< 1e-12` in float64 across `d ∈ {2, 3, 4, 6}`), `det(F) = +1`, gradient flow through `torch.linalg.solve`, and training convergence.

## License

MIT
