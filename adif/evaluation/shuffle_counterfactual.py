"""
Knock-Out Counterfactual Evaluation: Cross-Region Sample Pairing Shuffling Test.

Given S=32 full-scene trajectory samples {Y^(1), ..., Y^(S)} predicted by a model:
  - Every region's marginal trajectory set {Y_A^(1..S)}, {Y_B^(1..S)} is kept 100% INTACT.
  - Thus per-point L2, per-point variance, and intra-region rigid consistency NEVER change.
  - We randomly permute the sample index ordering of Region B: Y_B^(pi(1..S)), breaking ONLY
    "which future of A co-occurs with which future of B".
  - Supports BOTH:
      (a) BEHAVIOR Mesh/Object regions (distinguishing Cross-Mesh same-object vs Cross-Object!),
      (b) Fixed 3D Spatial Voxel Regions (for DROID real-world data where no mesh IDs exist!).
"""

from typing import Dict, List, Optional, Tuple
import torch


@torch.no_grad()
def build_spatial_voxel_regions(
    scene_coord0: torch.Tensor,    # (Ns, 3) meters
    valid_mask0: torch.Tensor,     # (Ns,) bool
    base_flow_m: torch.Tensor,     # (T, Ns, 3) meters
    voxel_size: float = 0.12,
    min_points: int = 15,
    max_regions: int = 8,
) -> List[torch.Tensor]:
    """
    Model-agnostic fixed 3D spatial block partitioning for real-world datasets (e.g., DROID)
    that have no ground-truth mesh/object masks. Prioritizes blocks near predicted motion
    using frozen PointWorld's base flow so all compared models share identical evaluation regions!
    """
    coords = scene_coord0.float()
    rms = base_flow_m[1:].float().norm(dim=-1).pow(2).mean(dim=0).sqrt()  # (Ns,)
    vox = torch.floor(coords / voxel_size).long()                         # (Ns, 3)

    valid_idx = valid_mask0.nonzero(as_tuple=True)[0]
    if valid_idx.numel() < min_points * 2:
        return []

    unique_vox, inv = torch.unique(vox[valid_idx], dim=0, return_inverse=True)
    scored_masks: List[Tuple[float, torch.Tensor]] = []
    for v_id in range(unique_vox.shape[0]):
        member_local = (inv == v_id)
        if int(member_local.sum().item()) >= min_points:
            pt_indices = valid_idx[member_local]
            mask = torch.zeros_like(valid_mask0, dtype=torch.bool)
            mask[pt_indices] = True
            act_score = float(rms[pt_indices].mean().item())
            scored_masks.append((act_score, mask))

    scored_masks.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored_masks[:max_regions]]


@torch.no_grad()
def evaluate_region_pair_variogram_and_shuffle(
    samples_flow_m: torch.Tensor,       # (S, T, Ns, 3) single clip in meters
    gt_flow_m: torch.Tensor,            # (T, Ns, 3) meters
    mask_a: torch.Tensor,               # (Ns,) bool
    mask_b: torch.Tensor,               # (Ns,) bool
    p: float = 0.5,
    num_permutations: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Computes the axis-projected Cross-Region Relative Displacement Variogram Score:
      1) vs_intact:   with the model's learned joint sample pairing (s, s)
      2) vs_shuffled: averaged over `num_permutations` random permutations (s, pi(s)) of Region B
      3) pairing_gain: vs_shuffled - vs_intact (> 0 proves learned cross-region coupling is genuinely informative!)
    """
    S = samples_flow_m.shape[0]
    assert S >= 2 and mask_a.any() and mask_b.any()

    disp_a_pred = samples_flow_m[:, 1:, mask_a].float().mean(dim=2)  # (S, Tp, 3)
    disp_b_pred = samples_flow_m[:, 1:, mask_b].float().mean(dim=2)  # (S, Tp, 3)

    disp_a_gt = gt_flow_m[1:, mask_a].float().mean(dim=1)            # (Tp, 3)
    disp_b_gt = gt_flow_m[1:, mask_b].float().mean(dim=1)            # (Tp, 3)
    gt_moment = (disp_a_gt - disp_b_gt).abs().pow(p)                 # (Tp, 3)

    intact_moment = (disp_a_pred - disp_b_pred).abs().pow(p).mean(dim=0)
    vs_intact = float(((gt_moment - intact_moment) ** 2).mean().item())

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    shuf_vals = []
    for _ in range(num_permutations):
        perm = torch.randperm(S, generator=gen).to(samples_flow_m.device)
        # Ensure non-identity permutation when S >= 2
        if torch.all(perm == torch.arange(S, device=perm.device)):
            perm = torch.roll(perm, shifts=1)
        shuf_moment = (disp_a_pred - disp_b_pred[perm]).abs().pow(p).mean(dim=0)
        shuf_vals.append(float(((gt_moment - shuf_moment) ** 2).mean().item()))

    vs_shuffled = float(sum(shuf_vals) / len(shuf_vals))
    return {
        "vs_intact": vs_intact,
        "vs_shuffled": vs_shuffled,
        "pairing_gain": vs_shuffled - vs_intact,
    }


@torch.no_grad()
def evaluate_clip_cross_region_suite(
    samples_flow_m: torch.Tensor,                # (S, T, Ns, 3) meters
    gt_flow_m: torch.Tensor,                     # (T, Ns, 3) meters
    scene_coord0: torch.Tensor,                  # (Ns, 3) meters
    base_flow_m: torch.Tensor,                   # (T, Ns, 3) meters
    valid_mask: torch.Tensor,                    # (T, Ns) bool
    mesh_ids: Optional[torch.Tensor] = None,     # (Ns,) int64 optional BEHAVIOR mesh IDs
    object_ids: Optional[torch.Tensor] = None,   # (Ns,) int64 optional BEHAVIOR object IDs
    adjacent_thresh_m: float = 0.25,
    p: float = 0.5,
) -> Dict[str, float]:
    """
    Runs the full Cross-Region Variogram & Shuffling suite on a single clip:
      - If BEHAVIOR `mesh_ids` (and optional `object_ids`) are available, separately reports
        `cross_mesh_vs_*` and verified `cross_object_vs_*` across spatially adjacent pairs!
      - Always reports model-agnostic `spatial_voxel_vs_*` so BEHAVIOR and DROID share a common metric.
    """
    val_all = valid_mask[1:].all(dim=0)  # (Ns,)
    results: Dict[str, float] = {}

    # 1. Model-agnostic spatial voxel pairs (works on BOTH BEHAVIOR and DROID!)
    vox_masks = build_spatial_voxel_regions(scene_coord0, val_all, base_flow_m)
    if len(vox_masks) >= 2:
        vox_intact, vox_shuf = [], []
        centers = [scene_coord0[m].mean(dim=0) for m in vox_masks]
        for i in range(len(vox_masks)):
            for j in range(i + 1, len(vox_masks)):
                if float((centers[i] - centers[j]).norm().item()) <= adjacent_thresh_m * 1.5:
                    r = evaluate_region_pair_variogram_and_shuffle(
                        samples_flow_m, gt_flow_m, vox_masks[i], vox_masks[j], p=p
                    )
                    vox_intact.append(r["vs_intact"])
                    vox_shuf.append(r["vs_shuffled"])
        if vox_intact:
            results["spatial_voxel/vs_intact"] = sum(vox_intact) / len(vox_intact)
            results["spatial_voxel/vs_shuffled"] = sum(vox_shuf) / len(vox_shuf)
            results["spatial_voxel/pairing_gain"] = results["spatial_voxel/vs_shuffled"] - results["spatial_voxel/vs_intact"]

    # 2. BEHAVIOR Mesh & Object pairs (evaluation-only metadata)
    if mesh_ids is not None:
        uniq_m = torch.unique(mesh_ids[val_all & (mesh_ids >= 0)])
        mesh_masks = []
        mesh_centers = []
        mesh_obj = []
        for mid in uniq_m.tolist():
            m_mask = val_all & (mesh_ids == mid)
            if int(m_mask.sum().item()) >= 10:
                mesh_masks.append(m_mask)
                mesh_centers.append(scene_coord0[m_mask].mean(dim=0))
                if object_ids is not None:
                    oid = int(torch.mode(object_ids[m_mask]).values.item())
                else:
                    oid = mid
                mesh_obj.append(oid)

        cm_intact, cm_shuf = [], []
        co_intact, co_shuf = [], []
        for i in range(len(mesh_masks)):
            for j in range(i + 1, len(mesh_masks)):
                dist_ij = float((mesh_centers[i] - mesh_centers[j]).norm().item())
                if dist_ij <= adjacent_thresh_m:
                    r = evaluate_region_pair_variogram_and_shuffle(
                        samples_flow_m, gt_flow_m, mesh_masks[i], mesh_masks[j], p=p
                    )
                    cm_intact.append(r["vs_intact"])
                    cm_shuf.append(r["vs_shuffled"])
                    if mesh_obj[i] != mesh_obj[j]:
                        co_intact.append(r["vs_intact"])
                        co_shuf.append(r["vs_shuffled"])

        if cm_intact:
            results["cross_mesh/vs_intact"] = sum(cm_intact) / len(cm_intact)
            results["cross_mesh/vs_shuffled"] = sum(cm_shuf) / len(cm_shuf)
            results["cross_mesh/pairing_gain"] = results["cross_mesh/vs_shuffled"] - results["cross_mesh/vs_intact"]
        if co_intact:
            results["cross_object/vs_intact"] = sum(co_intact) / len(co_intact)
            results["cross_object/vs_shuffled"] = sum(co_shuf) / len(co_shuf)
            results["cross_object/pairing_gain"] = results["cross_object/vs_shuffled"] - results["cross_object/vs_intact"]

    return results
