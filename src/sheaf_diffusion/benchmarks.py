"""Synthetic heterophilic graph benchmarks comparing NeuralSheafNet vs. IsotropicGCN."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sheaf_diffusion.layers import IsotropicGCN, NeuralSheafNet


@dataclass(frozen=True)
class HeterophilicGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    edge_is_heterophilic: torch.Tensor
    train_mask: torch.Tensor
    test_mask: torch.Tensor
    empirical_homophily: float


def generate_heterophilic_graph(
    num_nodes: int = 600,
    num_classes: int = 4,
    in_features: int = 16,
    homophily: float = 0.15,
    avg_degree: int = 8,
    noise_std: float = 1.6,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> HeterophilicGraph:
    """Generate a multi-class contextual graph with tunable edge homophily h in [0, 1].

    Each class c has a mean prototype vector plus Gaussian noise; edges connect same-class nodes
    with probability `homophily` and different-class nodes (preferring cyclic neighbor class
    `(c + 1) % num_classes`) with probability `1 - homophily`. At low homophily, isotropic GCN
    averaging smears opposite-class signals while learned orthogonal sheaf transport can align them.
    """
    rng = np.random.default_rng(seed)
    labels = np.arange(num_nodes, dtype=np.int64) % num_classes
    rng.shuffle(labels)

    # Orthogonal-ish unit class prototypes
    prototypes = rng.normal(0.0, 1.0, size=(num_classes, in_features))
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True) + 1e-8
    feats = np.array(
        [prototypes[c] * 1.4 + rng.normal(0.0, noise_std, size=in_features) for c in labels],
        dtype=np.float32,
    )

    by_class = [np.where(labels == c)[0] for c in range(num_classes)]
    edges: set[tuple[int, int]] = set()
    half_deg = max(1, avg_degree // 2)

    for u in range(num_nodes):
        cu = int(labels[u])
        for _ in range(half_deg):
            if rng.random() < homophily:
                v = int(rng.choice(by_class[cu]))
            else:
                # Structured heterophily: mainly connect to cyclic next class
                target_c = (cu + 1) % num_classes if rng.random() < 0.75 else int(rng.choice([c for c in range(num_classes) if c != cu]))
                v = int(rng.choice(by_class[target_c]))
            if u != v:
                a, b = (u, v) if u < v else (v, u)
                edges.add((a, b))

    sorted_edges = sorted(edges)
    src = [u for u, _ in sorted_edges]
    dst = [v for _, v in sorted_edges]
    het = [1.0 if labels[u] != labels[v] else 0.0 for u, v in sorted_edges]
    emp_hom = 1.0 - float(np.mean(het)) if het else 0.0

    perm = rng.permutation(num_nodes)
    split = int(0.6 * num_nodes)
    train_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[perm[:split]] = True
    test_mask = ~train_mask

    dev = torch.device(device)
    return HeterophilicGraph(
        x=torch.tensor(feats, dtype=torch.float32, device=dev),
        edge_index=torch.tensor([src, dst], dtype=torch.long, device=dev),
        y=torch.tensor(labels, dtype=torch.long, device=dev),
        edge_is_heterophilic=torch.tensor(het, dtype=torch.float32, device=dev),
        train_mask=torch.tensor(train_mask, dtype=torch.bool, device=dev),
        test_mask=torch.tensor(test_mask, dtype=torch.bool, device=dev),
        empirical_homophily=round(emp_hom, 4),
    )


def run_heterophily_sweep(
    homophily_levels: tuple[float, ...] = (0.10, 0.30, 0.50, 0.85),
    epochs: int = 120,
    prefer_cuda: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark NeuralSheafNet vs. IsotropicGCN across a sweep of graph homophily ratios."""
    device = torch.device("cuda:0") if (prefer_cuda and torch.cuda.is_available()) else torch.device("cpu")
    rows: list[dict[str, Any]] = []

    for h in homophily_levels:
        torch.manual_seed(seed)
        g = generate_heterophilic_graph(homophily=h, seed=seed, device=device)

        sheaf = NeuralSheafNet(in_features=g.x.shape[1], num_classes=4, stalk_dim=4, channels=16, num_layers=2).to(device)
        opt_s = torch.optim.AdamW(sheaf.parameters(), lr=5e-3, weight_decay=5e-4)
        t0 = time.perf_counter()
        for _ in range(epochs):
            sheaf.train()
            opt_s.zero_grad()
            out = sheaf(g.x, g.edge_index)
            loss = F.cross_entropy(out["node_logits"][g.train_mask], g.y[g.train_mask])
            loss.backward()
            opt_s.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        sheaf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        sheaf.eval()
        with torch.no_grad():
            ev = sheaf(g.x, g.edge_index)
            sheaf_acc = float((ev["node_logits"][g.test_mask].argmax(dim=-1) == g.y[g.test_mask]).float().mean().item())
            orth_err = float(ev["max_orthogonality_error"].item())

        torch.manual_seed(seed)
        gcn = IsotropicGCN(in_features=g.x.shape[1], num_classes=4, hidden_dim=64).to(device)
        opt_g = torch.optim.AdamW(gcn.parameters(), lr=5e-3, weight_decay=5e-4)
        for _ in range(epochs):
            gcn.train()
            opt_g.zero_grad()
            loss_g = F.cross_entropy(gcn(g.x, g.edge_index)[g.train_mask], g.y[g.train_mask])
            loss_g.backward()
            opt_g.step()
        gcn.eval()
        with torch.no_grad():
            gcn_acc = float((gcn(g.x, g.edge_index)[g.test_mask].argmax(dim=-1) == g.y[g.test_mask]).float().mean().item())

        rows.append(
            {
                "target_homophily": h,
                "empirical_homophily": g.empirical_homophily,
                "sheaf_test_acc": round(sheaf_acc, 4),
                "gcn_test_acc": round(gcn_acc, 4),
                "sheaf_margin": round(sheaf_acc - gcn_acc, 4),
                "cayley_max_orth_error": float(f"{orth_err:.2e}"),
                "sheaf_train_ms": sheaf_ms,
            }
        )

    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Orthogonal Neural Sheaf Diffusion vs. Isotropic GCN.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()
    report = run_heterophily_sweep(epochs=args.epochs, prefer_cuda=not args.cpu)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
