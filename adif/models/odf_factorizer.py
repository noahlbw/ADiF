"""
Innovation 1: Action-Aware Overlapping Dynamical Factorization (ODF).

Decomposes dense 3D scene points (Ns ~ 12,000) into K=32 overlapping dynamical factors
without requiring object/part segmentation masks:
  1. Action-Biased Farthest Point Sampling selects K spatial anchors covering the scene
     with higher density near predicted motion.
  2. Each point evaluates Sigmoid (overlapping) or Softmax (ablation) membership weights
     over its top-m=4 nearest anchors using fused scene-action features, relative 3D
     offsets, and frozen base trajectory summaries.
  3. An explicit learnable background retention weight b_{i,0} lets static background
     points cleanly preserve PointWorld's zero-motion prediction (protecting Static-point L2).
"""

from contextlib import nullcontext
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def batched_action_biased_fps(
    coords: torch.Tensor,          # (B, Ns, 3) meters
    exists_mask: torch.Tensor,     # (B, Ns) bool
    motion_rms: torch.Tensor,      # (B, Ns) meters
    K: int = 32,
    motion_boost: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Deterministic GPU farthest-point anchor selection weighted by predicted motion activity.
    Guarantees all anchors lie on valid points (when valid points >= 1) and avoids early
    factor collapse seen in unconstrained learned query slots.
    """
    B, Ns, _ = coords.shape
    device = coords.device
    anchor_idx = torch.zeros(B, K, dtype=torch.long, device=device)
    min_dist_sq = torch.full((B, Ns), 1e10, device=device, dtype=torch.float32)

    # Anchor 0: valid point with largest predicted base motion (falls back to index 0 if all static)
    init_score = torch.where(exists_mask, motion_rms, torch.full_like(motion_rms, -1e9))
    farthest = init_score.argmax(dim=1)  # (B,)

    batch_arange = torch.arange(B, device=device)
    max_mot = motion_rms.amax(dim=1, keepdim=True).clamp_min(0.05)
    boost = 1.0 + motion_boost * (motion_rms / max_mot).clamp(0.0, 1.0)

    for k in range(K):
        anchor_idx[:, k] = farthest
        chosen_xyz = coords[batch_arange, farthest].unsqueeze(1)  # (B, 1, 3)
        dist_sq = ((coords - chosen_xyz) ** 2).sum(dim=-1)        # (B, Ns)
        min_dist_sq = torch.minimum(min_dist_sq, dist_sq)
        candidate_score = torch.where(
            exists_mask,
            min_dist_sq * boost,
            torch.full_like(min_dist_sq, -1.0),
        )
        farthest = candidate_score.argmax(dim=1)

    anchor_xyz = torch.gather(coords, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, 3))
    return anchor_xyz, anchor_idx


class ActionAwareOverlappingFactorizer(nn.Module):
    def __init__(
        self,
        in_dim: int = 256,
        factor_dim: int = 128,
        hidden_dim: int = 192,
        K: int = 32,
        top_m: int = 4,
        T_pred: int = 10,
        assign_mode: str = "sigmoid",
        fps_motion_boost: float = 2.0,
        use_bg_retention_gate: bool = True,
    ):
        super().__init__()
        assert assign_mode in ("sigmoid", "softmax")
        self.in_dim = in_dim
        self.factor_dim = factor_dim
        self.K = K
        self.top_m = min(top_m, K)
        self.T_pred = T_pred
        self.assign_mode = assign_mode
        self.fps_motion_boost = fps_motion_boost
        self.use_bg_retention_gate = use_bg_retention_gate

        self.point_encoder = nn.Sequential(
            nn.Linear(in_dim + 3 * T_pred + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, factor_dim),
            nn.LayerNorm(factor_dim),
        )

        # Pairwise local membership network over (pt_emb, anchor_emb, rel_xyz, dist, rel_base_end_disp)
        self.assign_mlp = nn.Sequential(
            nn.Linear(factor_dim * 2 + 7, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, factor_dim // 2),
            nn.GELU(),
            nn.Linear(factor_dim // 2, 1),
        )

        if self.use_bg_retention_gate:
            # Identity Static Frame (k=0, T_0 = I in SE(3)) conditioned on motion & continuous action proximity
            self.bg_gate_mlp = nn.Sequential(
                nn.Linear(factor_dim + 4, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            # Bias > 0 so far static background defaults smoothly to the Identity Frame k=0
            nn.init.constant_(self.bg_gate_mlp[-1].bias, 1.2)

        self.factor_refine = nn.Sequential(
            nn.Linear(factor_dim + 3 * T_pred, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, factor_dim),
            nn.LayerNorm(factor_dim),
        )

        # Learnable articulated hinge pivot offset: p_k = c_{k,0} + 0.25 * tanh(pivot_mlp(u_k))
        self.pivot_mlp = nn.Sequential(
            nn.Linear(factor_dim, factor_dim // 2),
            nn.GELU(),
            nn.Linear(factor_dim // 2, 3),
        )
        nn.init.zeros_(self.pivot_mlp[-1].weight)
        nn.init.zeros_(self.pivot_mlp[-1].bias)

    def forward(
        self,
        scene_coord0: torch.Tensor,       # (B, Ns, 3) meters
        scene_exists0: torch.Tensor,      # (B, Ns) bool
        padded_scene_feat: torch.Tensor,  # (B, Ns, D)
        base_flow_m: torch.Tensor,        # (B, T, Ns, 3) meters
        robot_coord_seq: torch.Tensor = None,  # (B, T, Nr, 3) optional swept robot trajectory
        robot_exists: torch.Tensor = None,     # (B, T, Nr) optional bool
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if scene_coord0.is_cuda else nullcontext()
        with autocast_off:
            coords = scene_coord0.float()
            feat = padded_scene_feat.float()
            flow_fut = base_flow_m[:, 1:].float()                               # (B, T_pred, Ns, 3)
            B, Tp, Ns, _ = flow_fut.shape

            flow_flat = flow_fut.permute(0, 2, 1, 3).reshape(B, Ns, Tp * 3)     # (B, Ns, 30)
            motion_rms = flow_fut.norm(dim=-1).pow(2).mean(dim=1).sqrt()        # (B, Ns)
            end_disp = flow_fut[:, -1]                                          # (B, Ns, 3)

            # Continuous spatiotemporal swept action-proximity kernel (wakes up PW false-negative objects!)
            if robot_coord_seq is not None and robot_exists is not None:
                r_fut = robot_coord_seq[:, 1:].float()                          # (B, Tp, Nr, 3)
                re_fut = robot_exists[:, 1:]                                    # (B, Tp, Nr)
                stride = max(1, r_fut.shape[2] // 32)
                r_sub = r_fut[:, :, ::stride].reshape(B, -1, 3)                 # (B, Tp*Nr', 3)
                re_sub = re_fut[:, :, ::stride].reshape(B, -1)                  # (B, Tp*Nr')
                d_swept = torch.cdist(coords, r_sub).masked_fill(~re_sub.unsqueeze(1), 5.0).amin(dim=-1)
                d_swept = d_swept.clamp(max=5.0)                                # (B, Ns)
                phi_near = torch.exp(-d_swept / 0.15)
                phi_mid = torch.exp(-d_swept / 0.40)
                action_prox = torch.stack([d_swept, phi_near, phi_mid], dim=-1) # (B, Ns, 3)
            else:
                phi_near = motion_rms.new_zeros(B, Ns)
                action_prox = torch.cat(
                    [motion_rms.new_full((B, Ns, 1), 5.0), motion_rms.new_zeros(B, Ns, 2)], dim=-1
                )

            # 1. Select K anchors via Action-Swept FPS (covers both moving & robot-approached objects without starving scene)
            fps_activity = motion_rms + 0.015 * phi_near
            anchor_xyz, anchor_idx = batched_action_biased_fps(
                coords, scene_exists0, fps_activity, K=self.K, motion_boost=self.fps_motion_boost
            )

            # 2. Encode per-point dynamical embedding
            pt_in = torch.cat([feat, flow_flat, motion_rms.unsqueeze(-1), action_prox], dim=-1)
            pt_emb = self.point_encoder(pt_in)                                  # (B, Ns, Df)
            anchor_emb = torch.gather(
                pt_emb, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, self.factor_dim)
            )                                                                   # (B, K, Df)
            anchor_end_disp = torch.gather(
                end_disp, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, 3)
            )                                                                   # (B, K, 3)

            # 3. Local top-m candidate anchors per point
            dists = torch.cdist(coords, anchor_xyz)                             # (B, Ns, K)
            knn_dists, knn_idx = torch.topk(dists, k=self.top_m, dim=-1, largest=False)  # (B, Ns, m)

            knn_xyz = torch.gather(
                anchor_xyz.unsqueeze(1).expand(-1, Ns, -1, -1),
                2, knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3),
            )
            knn_emb = torch.gather(
                anchor_emb.unsqueeze(1).expand(-1, Ns, -1, -1),
                2, knn_idx.unsqueeze(-1).expand(-1, -1, -1, self.factor_dim),
            )
            knn_end_disp = torch.gather(
                anchor_end_disp.unsqueeze(1).expand(-1, Ns, -1, -1),
                2, knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3),
            )

            rel_xyz = coords.unsqueeze(2) - knn_xyz                             # (B, Ns, m, 3)
            rel_end = end_disp.unsqueeze(2) - knn_end_disp                      # (B, Ns, m, 3)
            pair_feat = torch.cat(
                [
                    pt_emb.unsqueeze(2).expand(-1, -1, self.top_m, -1),
                    knn_emb,
                    rel_xyz,
                    knn_dists.unsqueeze(-1),
                    rel_end,
                ],
                dim=-1,
            )
            logits = self.assign_mlp(pair_feat).squeeze(-1)                     # (B, Ns, m)

            if self.assign_mode == "sigmoid":
                local_w = torch.sigmoid(logits)
            else:
                local_w = torch.softmax(logits, dim=-1)

            valid_f = scene_exists0.unsqueeze(-1).float()
            local_w = local_w * valid_f

            B_raw = pt_emb.new_zeros(B, Ns, self.K)
            B_raw.scatter_(2, knn_idx, local_w)                                 # (B, Ns, K)

            if self.use_bg_retention_gate and self.assign_mode == "sigmoid":
                b_bg = F.softplus(
                    self.bg_gate_mlp(
                        torch.cat([pt_emb, motion_rms.unsqueeze(-1), action_prox], dim=-1)
                    ).squeeze(-1)
                )  # (B, Ns)
            else:
                b_bg = pt_emb.new_zeros(B, Ns)

            denom = B_raw.sum(dim=-1, keepdim=True) + b_bg.unsqueeze(-1) + 1e-6
            B_tilde = (B_raw / denom) * valid_f                                 # (B, Ns, K)

            # 4. Aggregate initial factor descriptors & base trajectories c^0_{k,t}
            mass = B_raw.sum(dim=1).unsqueeze(-1) + 1e-5                        # (B, K, 1)
            pooled_emb = torch.einsum("bnk,bnd->bkd", B_raw, pt_emb) / mass     # (B, K, Df)

            pts_traj_base = coords.unsqueeze(1) + base_flow_m.float()           # (B, T, Ns, 3)
            c_traj_base = (
                torch.einsum("bnk,btnx->btkx", B_raw, pts_traj_base) / mass.unsqueeze(1)
            )                                                                   # (B, T, K, 3)
            # Fallback to anchor_xyz if a factor receives near-zero weight
            empty_factor = (B_raw.sum(dim=1) < 1e-4).view(B, 1, self.K, 1)
            c_traj_base = torch.where(empty_factor, anchor_xyz.unsqueeze(1), c_traj_base)

            c_disp_flat = (c_traj_base[:, 1:] - c_traj_base[:, :1]).permute(0, 2, 1, 3).reshape(B, self.K, Tp * 3)
            u_init = self.factor_refine(torch.cat([pooled_emb, c_disp_flat], dim=-1))  # (B, K, Df)
            pivots = c_traj_base[:, 0] + 0.25 * torch.tanh(self.pivot_mlp(u_init))     # (B, K, 3)

        return {
            "B_raw": B_raw,               # (B, Ns, K) in [0, 1]
            "B_tilde": B_tilde,           # (B, Ns, K) normalized with Identity Frame k=0 slack
            "b_bg": b_bg,                 # (B, Ns)
            "anchor_xyz": anchor_xyz,     # (B, K, 3)
            "c0": c_traj_base[:, 0],      # (B, K, 3)
            "pivots": pivots,             # (B, K, 3) adaptive hinge pivots p_k
            "c_traj_base": c_traj_base,   # (B, T, K, 3) meters
            "u_init": u_init,             # (B, K, Df)
            "motion_rms": motion_rms,     # (B, Ns)
        }
