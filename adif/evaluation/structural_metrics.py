"""
Structural, Contact, Intra-Link Drift, and Episode-Level Paired Bootstrap CI Metrics.

Crucial Scientific Rule:
  - Ground-truth mesh/link IDs (from BEHAVIOR's local_scene_points) are used EXCLUSIVELY
    at evaluation time to measure Intra-Link Drift, Cross-Mesh Variogram Score, and
    Cross-Object Variogram Score. They are NEVER passed as inputs to any model!
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


@torch.no_grad()
def compute_contact_and_proximity_l2(
    pred_flows: torch.Tensor,             # (B, T, Ns, 3) meters
    gt_flows: torch.Tensor,               # (B, T, Ns, 3) meters
    robot_flows: torch.Tensor,            # (B, T, Nr, 3) meters
    robot_exists: torch.Tensor,           # (B, T, Nr) bool
    pred_exists_supervised: torch.Tensor, # (B, T, Ns) bool
    moved_mask: torch.Tensor,             # (B, T, Ns) bool
    contact_radius_m: float = 0.12,
) -> Dict[str, float]:
    """
    Computes Contact-Zone L2 (points within 12cm of future robot gripper trajectory)
    and Secondary/Indirect Moving L2 (moving points > 12cm away from robot gripper,
    i.e., secondary objects pushed via multi-hop A->B contact!).
    """
    B, T, Ns, _ = pred_flows.shape
    l2 = torch.norm(pred_flows[:, 1:] - gt_flows[:, 1:], dim=-1)  # (B, Tp, Ns)
    pts_t0 = gt_flows[:, 0]                                       # (B, Ns, 3)

    # Minimum distance from initial point position to ANY future robot point
    r_fut = robot_flows[:, 1:]                                    # (B, Tp, Nr, 3)
    re_fut = robot_exists[:, 1:]                                  # (B, Tp, Nr)
    stride = max(1, r_fut.shape[2] // 32)
    r_flat = r_fut[:, :, ::stride].reshape(B, -1, 3)
    re_flat = re_fut[:, :, ::stride].reshape(B, -1)

    d_rob = torch.cdist(pts_t0.float(), r_flat.float())           # (B, Ns, Tp*Nr_sub)
    d_rob = d_rob.masked_fill(~re_flat.unsqueeze(1), 1e6).amin(dim=-1)  # (B, Ns)
    near_robot = (d_rob <= contact_radius_m).unsqueeze(1).expand_as(l2)  # (B, Tp, Ns)

    sup = pred_exists_supervised[:, 1:]
    mov = moved_mask[:, 1:]

    direct_mask = sup & mov & near_robot
    indirect_mask = sup & mov & (~near_robot)  # Multi-hop A -> B pushed points!

    return {
        "contact_direct_moved_l2": float(l2[direct_mask].mean().item()) if direct_mask.any() else float("nan"),
        "secondary_indirect_moved_l2": float(l2[indirect_mask].mean().item()) if indirect_mask.any() else float("nan"),
    }


@torch.no_grad()
def compute_intra_link_rigid_drift(
    pred_flows: torch.Tensor,       # (T, Ns, 3) single sample in meters
    gt_flows: torch.Tensor,         # (T, Ns, 3) single sample in meters
    mesh_ids: torch.Tensor,         # (Ns,) int64 mesh/link IDs (-1 for background/unknown)
    valid_mask: torch.Tensor,       # (T, Ns) bool
    moved_mask: torch.Tensor,       # (T, Ns) bool
    pairs_per_link: int = 64,
) -> float:
    """
    Measures rigid-body geometric distortion ("Link Drift") inside moving rigid links:
    For point pairs (p, q) belonging to the SAME rigid link m, their pairwise Euclidean
    distance is invariant under any rigid SE(3) motion. Link Drift measures:
      mean_{t, m, (p,q) in m} | ||hat_X_{p,t} - hat_X_{q,t}||_2 - ||X*_{p,t} - X*_{q,t}||_2 |
    """
    val_all_t = valid_mask[1:].all(dim=0)        # (Ns,)
    mov_any_t = moved_mask[1:].any(dim=0)        # (Ns,)
    unique_links = torch.unique(mesh_ids[val_all_t & mov_any_t & (mesh_ids >= 0)])
    if unique_links.numel() == 0:
        return float("nan")

    drifts = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)

    for link_id in unique_links.tolist():
        pts_idx = (val_all_t & (mesh_ids == link_id)).nonzero(as_tuple=True)[0]
        if pts_idx.numel() < 4:
            continue
        num_p = min(pairs_per_link, pts_idx.numel() * (pts_idx.numel() - 1) // 2)
        ia = pts_idx[torch.randint(0, pts_idx.numel(), (num_p,), generator=gen).to(pts_idx.device)]
        ib = pts_idx[torch.randint(0, pts_idx.numel(), (num_p,), generator=gen).to(pts_idx.device)]
        distinct = ia != ib
        if not distinct.any():
            continue
        ia, ib = ia[distinct], ib[distinct]

        pred_d = (pred_flows[1:, ia] - pred_flows[1:, ib]).norm(dim=-1)  # (Tp, P)
        gt_d = (gt_flows[1:, ia] - gt_flows[1:, ib]).norm(dim=-1)        # (Tp, P)
        drifts.append((pred_d - gt_d).abs().mean().item())

    return float(np.mean(drifts)) if drifts else float("nan")


def paired_episode_bootstrap_ci(
    episode_scores_a: Dict[str, List[float]],
    episode_scores_b: Dict[str, List[float]],
    num_bootstrap: int = 2000,
    ci_alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Computes Paired Episode-Level Bootstrap 95% Confidence Interval for (Method B - Method A).
    Resamples at the EPISODE level (never at the clip or point level!), preventing inflated
    statistical significance from overlapping clips or correlated points within an episode.
    """
    common_eps = sorted(set(episode_scores_a.keys()) & set(episode_scores_b.keys()))
    if len(common_eps) < 2:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan")}

    ep_means_a = np.array([np.nanmean(episode_scores_a[ep]) for ep in common_eps], dtype=np.float64)
    ep_means_b = np.array([np.nanmean(episode_scores_b[ep]) for ep in common_eps], dtype=np.float64)
    valid = np.isfinite(ep_means_a) & np.isfinite(ep_means_b)
    diffs = ep_means_b[valid] - ep_means_a[valid]
    N = diffs.shape[0]
    if N < 2:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan")}

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, N, size=(num_bootstrap, N))
    boot_means = diffs[boot_idx].mean(axis=1)

    low = float(np.quantile(boot_means, ci_alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - ci_alpha / 2.0))
    p_pos = np.mean(boot_means >= 0.0)
    p_neg = np.mean(boot_means <= 0.0)
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "num_episodes": int(N),
        "mean_diff": float(diffs.mean()),
        "ci_low": low,
        "ci_high": high,
        "p_two_sided": p_val,
    }
