"""Pure-PyTorch Orthogonal Neural Sheaf Diffusion (Cayley SO(d) transport)."""

from sheaf_diffusion.benchmarks import (
    HeterophilicGraph,
    generate_heterophilic_graph,
    run_heterophily_sweep,
)
from sheaf_diffusion.cayley import cayley_orthogonal_map, orthogonality_error
from sheaf_diffusion.layers import IsotropicGCN, NeuralSheafNet, OrthogonalSheafConv

__all__ = [
    "HeterophilicGraph",
    "IsotropicGCN",
    "NeuralSheafNet",
    "OrthogonalSheafConv",
    "cayley_orthogonal_map",
    "generate_heterophilic_graph",
    "orthogonality_error",
    "run_heterophily_sweep",
]
