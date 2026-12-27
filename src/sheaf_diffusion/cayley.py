"""Exact Cayley parametrization of Special Orthogonal matrices SO(d)."""

from __future__ import annotations

import torch


def skew_param_count(stalk_dim: int) -> int:
    """Number of independent upper-triangular entries in a d x d skew-symmetric matrix."""
    if stalk_dim < 2:
        raise ValueError(f"stalk_dim must be >= 2 for SO(d), got {stalk_dim}")
    return (stalk_dim * (stalk_dim - 1)) // 2


def cayley_orthogonal_map(skew_params: torch.Tensor, stalk_dim: int) -> torch.Tensor:
    """Map unconstrained upper-triangular parameters to exact SO(d) matrices via Cayley transform.

    Given a strictly upper-triangular tensor U filled from `skew_params`, form the skew-symmetric
    generator A = U - U^T (so A^T = -A). The Cayley transform:

        F = (I + A)^{-1} (I - A) = (I - A) (I + A)^{-1}

    satisfies F^T F = I_d and det(F) = +1 identically for every real skew-symmetric A, ensuring
    norm-preserving parallel transport along graph edges.

    Args:
        skew_params: Tensor of shape (..., d*(d-1)//2).
        stalk_dim: Stalk dimension d >= 2.

    Returns:
        Batch of orthogonal matrices of shape (..., d, d).
    """
    expected = skew_param_count(stalk_dim)
    if skew_params.shape[-1] != expected:
        raise ValueError(f"Expected last dim {expected} for stalk_dim={stalk_dim}, got {skew_params.shape[-1]}")

    lead_shape = skew_params.shape[:-1]
    flat = skew_params.reshape(-1, expected)
    batch = flat.shape[0]
    device = flat.device
    dtype = flat.dtype

    u = torch.zeros((batch, stalk_dim, stalk_dim), device=device, dtype=dtype)
    idx = torch.triu_indices(stalk_dim, stalk_dim, offset=1, device=device)
    u[:, idx[0], idx[1]] = flat
    skew_a = u - u.transpose(-1, -2)

    eye = torch.eye(stalk_dim, device=device, dtype=dtype).unsqueeze(0).expand(batch, -1, -1)
    orth = torch.linalg.solve(eye + skew_a, eye - skew_a)
    return orth.reshape(*lead_shape, stalk_dim, stalk_dim)


def orthogonality_error(mats: torch.Tensor) -> torch.Tensor:
    """Return max absolute deviation ||F^T F - I||_inf across a batch of square matrices."""
    d = mats.shape[-1]
    eye = torch.eye(d, device=mats.device, dtype=mats.dtype)
    gram = mats.transpose(-1, -2) @ mats
    return (gram - eye).abs().max()
