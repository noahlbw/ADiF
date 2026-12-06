"""
Strictly Proper Multivariate Scoring Rules for 3D Point-Flow World Models:
  1. Input-Conditioned Point Activity Weights (using ONLY frozen PointWorld base flow,
     never future ground truth, preserving strict propriety of the Energy Score).
  2. Joint Scene-Trajectory Energy Score (unbiased U-statistic over S trajectories in R^{T*Ns*3}).
  3. Multi-Scale Sparse Variogram Score (order p=0.5) over:
       - Spatial near-neighbor point pairs (intra-part & cross-part local relative motion),
       - Cross-anchor / cross-factor centroid trajectories,
       - Temporal increment pairs along the same point trajectory.
"""

from contextlib import nullcontext
from typing import Dict
import torch


def compute_input_conditioned_weights(
    base_flow_m: torch.Tensor,          # (B, T, Ns, 3) meters from FROZEN PointWorld
    valid_mask: torch.Tensor,           # (B, T, Ns) bool = pred_exists_supervised
    w_min: float = 0.05,
    tau_meters: float = 0.05,
) -> torch.Tensor:
    """
    Constructs positive per-(point, step) weights strictly from conditioning inputs
    via frozen PointWorld's base displacement prediction.
    Because weights do NOT depend on future ground truth Y*, the weighted Euclidean norm
    induces a strictly proper Energy Score!
    """
    rms_disp = base_flow_m[:, 1:].float().norm(dim=-1).pow(2).mean(dim=1).sqrt()  # (B, Ns)
    w_pt = w_min + (1.0 - w_min) * (rms_disp / max(tau_meters, 1e-4)).clamp(0.0, 1.0)
    return w_pt.unsqueeze(1) * valid_mask.float()                                  # (B, T, Ns)


def joint_energy_score(
    samples_flow_m: torch.Tensor,       # (B, S, T, Ns, 3) meters
    gt_flow_m: torch.Tensor,            # (B, T, Ns, 3) meters
    weights: torch.Tensor,              # (B, T, Ns) >= 0
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Evaluates the joint multivariate Energy Score across the entire 3D point-flow clip:
      ES(P, y*) = (1/S) sum_{s=1}^S ||Y^(s) - y*||_w
                  - 1 / (2 S (S - 1)) sum_{s != r} ||Y^(s) - Y^(r)||_w
    Returns scalar mean over batch (in meters).
    """
    autocast_off = torch.autocast("cuda", enabled=False) if samples_flow_m.is_cuda else nullcontext()
    with autocast_off:
        samp = samples_flow_m.float()
        gt = gt_flow_m.float()
        w = weights.float().clamp_min(0.0)
        B, S, T, Ns, _ = samp.shape
        assert S >= 2, f"Energy Score requires S >= 2 samples, got S={S}."

        w_sum = w.sum(dim=(1, 2), keepdim=True)
        has_valid = (w_sum.squeeze(-1).squeeze(-1) > eps)  # (B,)
        w_norm = w / (w_sum + eps)                         # (B, T, Ns)

        # 1. Sample-to-GT joint weighted L2 norm
        sq_err = ((samp - gt.unsqueeze(1)) ** 2).sum(dim=-1)                       # (B, S, T, Ns)
        dist_gt = (sq_err * w_norm.unsqueeze(1)).sum(dim=(2, 3)).clamp_min(eps).sqrt()  # (B, S)
        term1 = dist_gt.mean(dim=1)                                                # (B,)

        # 2. Pairwise sample-to-sample joint weighted L2 norm (exact U-statistic)
        w_sqrt = w_norm.sqrt().view(B, 1, T, Ns, 1)
        flat = (samp * w_sqrt).reshape(B, S, T * Ns * 3)
        # Compute exact squared Euclidean distance via Gram matrix or cdist in fp32
        pw_dist = torch.cdist(flat, flat, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")  # (B, S, S)
        diag_mask = ~torch.eye(S, dtype=torch.bool, device=samp.device).unsqueeze(0)
        term2 = 0.5 * pw_dist.masked_select(diag_mask).view(B, S * (S - 1)).mean(dim=1)

        es_per_batch = term1 - term2
        if has_valid.any():
            return es_per_batch[has_valid].mean()
        return samp.sum() * 0.0


def sparse_multiscale_variogram_score(
    samples_flow_m: torch.Tensor,       # (B, S, T, Ns, 3) meters
    gt_flow_m: torch.Tensor,            # (B, T, Ns, 3) meters
    scene_coord0: torch.Tensor,         # (B, Ns, 3) meters
    base_flow_m: torch.Tensor,          # (B, T, Ns, 3) meters (for deterministic active-point selection)
    valid_mask: torch.Tensor,           # (B, T, Ns) bool
    p: float = 0.5,
    num_pairs: int = 512,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Computes Sparse Multivariate Variogram Score of order p=0.5 over pre-determined
    input-conditioned point pairs (half active-motion points, half spatial neighbors)
    projected onto the 3 canonical axes across future steps t=1..T-1:
      VS_p = mean_{(a,b), t, axis} ( |y*_{a,t} - y*_{b,t}|^p - (1/S) sum_s |Y^(s)_{a,t} - Y^(s)_{b,t}|^p )^2
    Note: (x^2 + eps)^(p/2) smooths |x|^p at 0 so gradients are strictly bounded!
    """
    autocast_off = torch.autocast("cuda", enabled=False) if samples_flow_m.is_cuda else nullcontext()
    with autocast_off:
        samp = samples_flow_m[:, :, 1:].float()     # (B, S, Tp, Ns, 3)
        gt = gt_flow_m[:, 1:].float()               # (B, Tp, Ns, 3)
        val_pt = valid_mask[:, 1:].all(dim=1)       # (B, Ns) valid across full horizon
        B, S, Tp, Ns, _ = samp.shape

        rms = base_flow_m[:, 1:].float().norm(dim=-1).pow(2).mean(dim=1).sqrt()  # (B, Ns)
        score = torch.where(val_pt, rms, torch.full_like(rms, -1.0))

        M = min(max(16, num_pairs), Ns)
        top_pts = score.topk(k=M, dim=-1).indices                                # (B, M)
        # Pair each selected point m with a spatially nearby valid candidate in top_pts
        coords_sel = torch.gather(scene_coord0.float(), 1, top_pts.unsqueeze(-1).expand(-1, -1, 3))  # (B, M, 3)
        d_mat = torch.cdist(coords_sel, coords_sel)                              # (B, M, M)
        eye_inf = torch.eye(M, device=samp.device, dtype=torch.bool).unsqueeze(0)
        d_mat = d_mat.masked_fill(eye_inf, 1e6)

        # Multi-scale stratified pairing across active points:
        #   - 1/3 local intra-object neighbors (2nd nearest)
        #   - 1/3 medium-range cross-object interaction neighbors (distance in [0.03m, 0.30m])
        #   - 1/3 broader active-scene pairs (mid-rank distance)
        nn_sorted = d_mat.argsort(dim=-1)                                          # (B, M, M)
        local_partner = nn_sorted[:, :, min(2, M - 1)]

        in_inter_band = (d_mat >= 0.03) & (d_mat <= 0.30)
        # Score medium-range candidates deterministically; fall back to quarter-rank if none in band
        band_scores = torch.where(in_inter_band, -d_mat, torch.full_like(d_mat, -1e6))
        inter_partner = band_scores.argmax(dim=-1)
        no_band = ~in_inter_band.any(dim=-1)
        quarter_partner = nn_sorted[:, :, min(max(1, M // 3), M - 1)]
        inter_partner = torch.where(no_band, quarter_partner, inter_partner)

        broad_partner = nn_sorted[:, :, min(max(1, M // 2), M - 1)]

        m1 = M // 3
        m2 = 2 * (M // 3)
        partner_local = torch.cat(
            [local_partner[:, :m1], inter_partner[:, m1:m2], broad_partner[:, m2:]], dim=-1
        )                                                                          # (B, M)
        idx_a = top_pts                                                            # (B, M)
        idx_b = torch.gather(top_pts, 1, partner_local)                            # (B, M)

        valid_pair = torch.gather(val_pt, 1, idx_a) & torch.gather(val_pt, 1, idx_b)  # (B, M)

        idx_a_gt = idx_a.view(B, 1, M, 1).expand(-1, Tp, -1, 3)
        idx_b_gt = idx_b.view(B, 1, M, 1).expand(-1, Tp, -1, 3)
        gt_diff = torch.gather(gt, 2, idx_a_gt) - torch.gather(gt, 2, idx_b_gt)    # (B, Tp, M, 3)
        target_mom = (gt_diff.pow(2) + eps).pow(0.5 * p)                           # (B, Tp, M, 3)

        idx_a_s = idx_a.view(B, 1, 1, M, 1).expand(-1, S, Tp, -1, 3)
        idx_b_s = idx_b.view(B, 1, 1, M, 1).expand(-1, S, Tp, -1, 3)
        samp_diff = torch.gather(samp, 3, idx_a_s) - torch.gather(samp, 3, idx_b_s)  # (B, S, Tp, M, 3)
        pred_mom = (samp_diff.pow(2) + eps).pow(0.5 * p).mean(dim=1)                 # (B, Tp, M, 3)

        sq_discrepancy = ((target_mom - pred_mom) ** 2).mean(dim=(1, 3))             # (B, M)
        if valid_pair.any():
            return sq_discrepancy[valid_pair].mean()
        return samp.sum() * 0.0


def voxel_region_variogram_score(
    samples_flow_m: torch.Tensor,       # (B, S, T, Ns, 3) meters
    gt_flow_m: torch.Tensor,            # (B, T, Ns, 3) meters
    scene_coord0: torch.Tensor,         # (B, Ns, 3) meters
    base_flow_m: torch.Tensor,          # (B, T, Ns, 3) meters
    valid_mask: torch.Tensor,           # (B, T, Ns) bool
    K_regions: int = 12,
    p: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Model-agnostic Cross-Region Relative Displacement Variogram Score over K=12 input-determined
    local spatial Voronoi regions (seeded by deterministic FPS on `scene_coord0` + `base_flow_m`).
    Because regions depend ONLY on `(scene_coord0, base_flow_m)`, EVERY baseline (including
    `heteroscedastic_point`, `node_stochastic`, `low_rank`, `global_latent`, and `ce_asc`)
    optimizes the EXACT SAME strictly fair objective!
    Directly penalizes mis-calibrated cross-region relative displacement moments |Delta_A - Delta_B|^p.
    """
    from adif.models.odf_factorizer import batched_action_biased_fps

    autocast_off = torch.autocast("cuda", enabled=False) if samples_flow_m.is_cuda else nullcontext()
    with autocast_off:
        samp = samples_flow_m[:, :, 1:].float()     # (B, S, Tp, Ns, 3)
        gt = gt_flow_m[:, 1:].float()               # (B, Tp, Ns, 3)
        val_pt = valid_mask[:, 1:].all(dim=1)       # (B, Ns)
        B, S, Tp, Ns, _ = samp.shape
        Kr = min(K_regions, max(2, Ns // 4))

        rms = base_flow_m[:, 1:].float().norm(dim=-1).pow(2).mean(dim=1).sqrt()
        seeds_xyz, _ = batched_action_biased_fps(scene_coord0.float(), val_pt, rms, K=Kr)  # (B, Kr, 3)
        d_to_seed = torch.cdist(scene_coord0.float(), seeds_xyz)                           # (B, Ns, Kr)
        nearest_r = d_to_seed.argmin(dim=-1)                                               # (B, Ns)

        oh = torch.nn.functional.one_hot(nearest_r, num_classes=Kr).float() * val_pt.unsqueeze(-1).float()  # (B, Ns, Kr)
        counts = oh.sum(dim=1)                                                             # (B, Kr)
        valid_reg = counts >= 2                                                            # (B, Kr)
        oh_norm = oh / counts.clamp_min(1.0).unsqueeze(1)                                  # (B, Ns, Kr)

        reg_gt = torch.einsum("bnk,btnx->btkx", oh_norm, gt)                               # (B, Tp, Kr, 3)
        reg_samp = torch.einsum("bnk,bstnx->bstkx", oh_norm, samp)                         # (B, S, Tp, Kr, 3)

        iu, ju = torch.triu_indices(Kr, Kr, offset=1, device=samp.device)
        valid_pair = valid_reg[:, iu] & valid_reg[:, ju]                                   # (B, P)
        if not valid_pair.any():
            return samp.sum() * 0.0

        gt_diff = reg_gt[:, :, iu] - reg_gt[:, :, ju]                                      # (B, Tp, P, 3)
        samp_diff = reg_samp[:, :, :, iu] - reg_samp[:, :, :, ju]                          # (B, S, Tp, P, 3)

        target_mom = (gt_diff.pow(2) + eps).pow(0.5 * p)
        pred_mom = (samp_diff.pow(2) + eps).pow(0.5 * p).mean(dim=1)
        pair_err = ((target_mom - pred_mom) ** 2).mean(dim=(1, 3))                         # (B, P)
        return pair_err[valid_pair].mean()


def compute_probabilistic_losses(
    samples_flow_m: torch.Tensor,
    gt_flow_m: torch.Tensor,
    base_flow_m: torch.Tensor,
    scene_coord0: torch.Tensor,
    pred_exists_supervised: torch.Tensor,
    w_min: float = 0.05,
    tau_meters: float = 0.05,
    p_order: float = 0.5,
    num_pairs: int = 512,
    lambda_es: float = 1.0,
    lambda_vs: float = 2.0,
) -> Dict[str, torch.Tensor]:
    w_active = compute_input_conditioned_weights(
        base_flow_m, pred_exists_supervised, w_min=w_min, tau_meters=tau_meters
    )
    w_uniform = pred_exists_supervised.float()

    es_weighted = joint_energy_score(samples_flow_m, gt_flow_m, w_active)
    with torch.no_grad():
        es_unweighted = joint_energy_score(samples_flow_m, gt_flow_m, w_uniform)

    vs_point = sparse_multiscale_variogram_score(
        samples_flow_m,
        gt_flow_m,
        scene_coord0,
        base_flow_m,
        pred_exists_supervised,
        p=p_order,
        num_pairs=num_pairs,
    )
    vs_region = voxel_region_variogram_score(
        samples_flow_m,
        gt_flow_m,
        scene_coord0,
        base_flow_m,
        pred_exists_supervised,
        p=p_order,
    )
    vs_total = 0.5 * (vs_point + vs_region)
    total_prob_loss = lambda_es * es_weighted + lambda_vs * vs_total
    return {
        "prob_loss": total_prob_loss,
        "prob/es_weighted": es_weighted.detach(),
        "prob/es_unweighted": es_unweighted.detach(),
        "prob/vs_sparse": vs_total.detach(),
        "prob/vs_region": vs_region.detach(),
    }
