"""
Structural Regularizers for Overlapping Dynamical Factorization (ODF) & TAG-Graph:
  1. L_sparse:      Encourages compact factor memberships B_{ik} so factors stay localized.
  2. L_cover:       Ensures supervised moving points are covered by at least one active factor.
  3. L_edge:        Encourages sparse time-varying interaction gates g_{e,t}.
  4. L_anticollapse: Prevents multiple factors from collapsing onto identical point subsets.
"""

from contextlib import nullcontext
from typing import Dict, Optional
import torch
import torch.nn.functional as F


def compute_factor_and_graph_regularizers(
    B_raw: Optional[torch.Tensor],              # (B, Ns, K) in [0, 1] or None
    gates_seq: Optional[torch.Tensor],          # (B, T_pred, E) in [0, 1] or None
    scene_exists0: torch.Tensor,                # (B, Ns) bool
    point_motion_weights: Optional[torch.Tensor] = None,  # (B, T, Ns) GT training weights (E1 only!)
    lambda_sparse: float = 1e-3,
    lambda_cover: float = 2e-3,
    lambda_edge: float = 1e-3,
    lambda_anticollapse: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    device = scene_exists0.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    if B_raw is None:
        return {
            "reg_loss": zero,
            "reg/sparse": zero,
            "reg/cover": zero,
            "reg/edge": zero,
            "reg/anticollapse": zero,
        }

    autocast_off = torch.autocast("cuda", enabled=False) if B_raw.is_cuda else nullcontext()
    with autocast_off:
        B_mat = B_raw.float()
        valid = scene_exists0.float()                       # (B, Ns)
        valid_count = valid.sum().clamp_min(1.0)

        # 1. Membership sparsity
        l_sparse = (B_mat * valid.unsqueeze(-1)).sum() / (valid_count * B_mat.shape[-1])

        # 2. Moving-point factor coverage (uses training-time motion weight m_i, NOT segmentation masks)
        if point_motion_weights is not None:
            m_i = point_motion_weights[:, 1:].float().mean(dim=1) * valid  # (B, Ns)
            max_b = B_mat.max(dim=-1).values                               # (B, Ns)
            l_cover = (m_i * ((1.0 - max_b) ** 2)).sum() / (m_i.sum() + 1e-6)
        else:
            l_cover = zero

        # 3. Edge gate sparsity
        if gates_seq is not None:
            l_edge = gates_seq.float().mean()
        else:
            l_edge = zero

        # 4. Anti-collapse cosine orthogonality across factor support profiles
        B_norm = F.normalize(B_mat * valid.unsqueeze(-1), p=2.0, dim=1, eps=1e-6)  # (B, Ns, K)
        gram = torch.matmul(B_norm.transpose(1, 2), B_norm)                        # (B, K, K)
        K = gram.shape[-1]
        off_diag = ~torch.eye(K, dtype=torch.bool, device=device).unsqueeze(0)
        # Allow partial overlap (threshold 0.35) while penalizing duplicate identical factors
        excess_sim = F.relu(gram.masked_select(off_diag) - 0.35)
        l_anticollapse = (excess_sim ** 2).mean()

        total_reg = (
            lambda_sparse * l_sparse
            + lambda_cover * l_cover
            + lambda_edge * l_edge
            + lambda_anticollapse * l_anticollapse
        )

    return {
        "reg_loss": total_reg,
        "reg/sparse": l_sparse.detach(),
        "reg/cover": l_cover.detach(),
        "reg/edge": l_edge.detach(),
        "reg/anticollapse": l_anticollapse.detach(),
    }
