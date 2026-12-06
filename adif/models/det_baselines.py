"""
Deterministic Refinement Baselines (G1 Group in Paper Table 1 & Table 2), carefully
parameter-matched (~1.8M trainable parameters) against ADiF-Det (ODF + TAG-Graph):
  1. PointwiseResidualMLPHead: Per-point deep residual MLP conditioned on fused scene feat,
     base predicted flow, and per-step distance to robot gripper points.
  2. SE3RigidGroupingHead: SE3-Nets style Softmax mutually-exclusive K=32 part masks with
     exact Lie-algebra so(3) Rodrigues exponential map rigid transformations.
  3. SlotStaticFactorHead: Slot-Attention style static grouping without explicit per-step
     action-gated graph propagation.
"""

from contextlib import nullcontext
from typing import Dict
import torch
import torch.nn as nn


def so3_exp_map(omega: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable Rodrigues formula mapping axis-angle omega (..., 3) -> R in SO(3) (..., 3, 3).
    Uses Taylor expansion near theta = 0 so gradients are completely smooth at zero initialization!
    """
    theta_sq = (omega ** 2).sum(dim=-1, keepdim=True)  # (..., 1)
    theta = (theta_sq + 1e-12).sqrt()                  # (..., 1)

    wx, wy, wz = omega.unbind(dim=-1)
    zero = torch.zeros_like(wx)
    K_mat = torch.stack(
        [
            zero, -wz, wy,
            wz, zero, -wx,
            -wy, wx, zero,
        ],
        dim=-1,
    ).reshape(omega.shape[:-1] + (3, 3))

    small = theta_sq < 1e-6
    # Exact Taylor series around 0: sin(t)/t ~ 1 - t^2/6, (1 - cos(t))/t^2 ~ 1/2 - t^2/24
    c1 = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta).unsqueeze(-1)
    c2 = torch.where(small, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12)).unsqueeze(-1)

    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K_mat)
    return eye + c1 * K_mat + c2 * (K_mat @ K_mat)


class PointwiseResidualMLPHead(nn.Module):
    """
    G1 Baseline 1: Parameter-matched (~1.82M params) pointwise residual MLP with residual blocks.
    Tests whether gains come merely from extra capacity + explicit robot-distance input.
    """

    def __init__(self, pw_dim: int = 256, T_pred: int = 10, width: int = 548, num_blocks: int = 4):
        super().__init__()
        self.T_pred = T_pred
        in_features = pw_dim + 3 * T_pred + T_pred + 3  # feat(256) + base_flow(30) + rob_dists(10) + xyz(3)
        self.stem = nn.Sequential(
            nn.Linear(in_features, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                )
                for _ in range(num_blocks)
            ]
        )
        self.out_proj = nn.Linear(width, 3 * T_pred)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        scene_coord0: torch.Tensor,       # (B, Ns, 3)
        scene_exists0: torch.Tensor,      # (B, Ns) bool
        padded_scene_feat: torch.Tensor,  # (B, Ns, D)
        base_flow_m: torch.Tensor,        # (B, T, Ns, 3)
        robot_coord_seq: torch.Tensor,    # (B, T, Nr, 3)
        robot_exists: torch.Tensor,       # (B, T, Nr) bool
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if scene_coord0.is_cuda else nullcontext()
        with autocast_off:
            B, Ns, _ = scene_coord0.shape
            coords = scene_coord0.float()
            pts_fut = coords.unsqueeze(1) + base_flow_m[:, 1:].float()   # (B, Tp, Ns, 3)
            r_fut = robot_coord_seq[:, 1:].float()                       # (B, Tp, Nr, 3)
            re_fut = robot_exists[:, 1:]                                 # (B, Tp, Nr)

            # Subsample robot points to <= 32 if Nr is large to keep cdist fast and light
            stride = max(1, r_fut.shape[2] // 32)
            r_sub = r_fut[:, :, ::stride]
            re_sub = re_fut[:, :, ::stride]
            d_rob = torch.cdist(pts_fut, r_sub).masked_fill(~re_sub.unsqueeze(2), 10.0).amin(dim=-1)  # (B, Tp, Ns)
            d_rob = d_rob.clamp(max=5.0).permute(0, 2, 1)                # (B, Ns, Tp)

            flow_flat = base_flow_m[:, 1:].float().permute(0, 2, 1, 3).reshape(B, Ns, self.T_pred * 3)
            h = self.stem(torch.cat([padded_scene_feat.float(), flow_flat, d_rob, coords], dim=-1))
            for blk in self.blocks:
                h = h + blk(h)

            valid = scene_exists0.unsqueeze(-1).float()
            delta_fut = self.out_proj(h * valid).view(B, Ns, self.T_pred, 3).permute(0, 2, 1, 3)
            delta_flow_m = torch.cat([delta_fut.new_zeros(B, 1, Ns, 3), delta_fut], dim=1)
            mu_flow_m = base_flow_m.float() + delta_flow_m

        return {
            "delta_flow_m": delta_flow_m,
            "mu_flow_m": mu_flow_m,
        }


class SE3RigidGroupingHead(nn.Module):
    """
    G1 Baseline 2 (SE3-Nets style): Mutually-exclusive Softmax rigid part masks (K=32) +
    SO(3) exponential map rotation & translation per part across T_pred steps (~1.80M params).
    """

    def __init__(self, pw_dim: int = 256, K: int = 32, T_pred: int = 10, hidden_dim: int = 512):
        super().__init__()
        self.K = K
        self.T_pred = T_pred

        self.mask_net = nn.Sequential(
            nn.Linear(pw_dim + 3 * T_pred + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, K),
        )
        self.part_encoder = nn.Sequential(
            nn.Linear(pw_dim + 3 * T_pred + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.se3_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6 * T_pred),  # (omega_x, omega_y, omega_z, t_x, t_y, t_z) per step
        )
        nn.init.zeros_(self.se3_decoder[-1].weight)
        nn.init.zeros_(self.se3_decoder[-1].bias)

    def forward(
        self,
        scene_coord0: torch.Tensor,
        scene_exists0: torch.Tensor,
        padded_scene_feat: torch.Tensor,
        base_flow_m: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if scene_coord0.is_cuda else nullcontext()
        with autocast_off:
            B, Ns, _ = scene_coord0.shape
            coords = scene_coord0.float()
            flow_flat = base_flow_m[:, 1:].float().permute(0, 2, 1, 3).reshape(B, Ns, self.T_pred * 3)
            pt_in = torch.cat([padded_scene_feat.float(), flow_flat, coords], dim=-1)

            masks = torch.softmax(self.mask_net(pt_in), dim=-1) * scene_exists0.unsqueeze(-1).float()  # (B, Ns, K)
            mass = masks.sum(dim=1).unsqueeze(-1) + 1e-5                                               # (B, K, 1)
            pivots = torch.einsum("bnk,bnx->bkx", masks, coords) / mass                                # (B, K, 3)

            pt_feat = self.part_encoder(pt_in)                                                         # (B, Ns, H)
            part_feat = torch.einsum("bnk,bnh->bkh", masks, pt_feat) / mass                            # (B, K, H)
            glob_ctx = part_feat.mean(dim=1, keepdim=True).expand_as(part_feat)

            se3_raw = self.se3_decoder(torch.cat([part_feat, glob_ctx], dim=-1))                       # (B, K, 6*Tp)
            se3_raw = se3_raw.view(B, self.K, self.T_pred, 6).permute(0, 2, 1, 3)                      # (B, Tp, K, 6)
            omega = se3_raw[..., :3]
            trans = se3_raw[..., 3:]
            R_mat = so3_exp_map(omega)                                                                 # (B, Tp, K, 3, 3)
            eye = torch.eye(3, device=coords.device, dtype=coords.dtype)
            dR = R_mat - eye                                                                           # Exact 0 when omega=0!

            rel_xyz = coords.unsqueeze(2) - pivots.unsqueeze(1)                                        # (B, Ns, K, 3)
            part_delta = trans.unsqueeze(2) + torch.einsum("btkxy,bnky->btnkx", dR, rel_xyz)           # (B, Tp, Ns, K, 3)
            delta_fut = torch.einsum("bnk,btnkx->btnx", masks, part_delta)                             # (B, Tp, Ns, 3)
            delta_flow_m = torch.cat([delta_fut.new_zeros(B, 1, Ns, 3), delta_fut], dim=1)
            mu_flow_m = base_flow_m.float() + delta_flow_m

        return {
            "delta_flow_m": delta_flow_m,
            "mu_flow_m": mu_flow_m,
            "B_raw": masks,
            "B_tilde": masks,
        }


class SlotStaticFactorHead(nn.Module):
    """
    G1 Baseline 3: Iterative Slot-Attention static grouping + Transformer slot self-attention (~1.83M params),
    lacking ODF's overlapping spatial anchor structure and TAG-Graph's trajectory-swept robot gating.
    """

    def __init__(self, pw_dim: int = 256, K: int = 32, slot_dim: int = 256, T_pred: int = 10, iters: int = 2):
        super().__init__()
        self.K = K
        self.slot_dim = slot_dim
        self.T_pred = T_pred
        self.iters = iters

        self.in_proj = nn.Sequential(
            nn.Linear(pw_dim + 3, slot_dim),
            nn.LayerNorm(slot_dim),
        )
        self.slots_mu = nn.Parameter(torch.randn(1, K, slot_dim) * 0.02)
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.k_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.v_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.slot_attn = nn.TransformerEncoderLayer(
            d_model=slot_dim, nhead=8, dim_feedforward=slot_dim * 3, batch_first=True
        )
        self.out_head = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, 3 * T_pred),
        )
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(
        self,
        scene_coord0: torch.Tensor,
        scene_exists0: torch.Tensor,
        padded_scene_feat: torch.Tensor,
        base_flow_m: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if scene_coord0.is_cuda else nullcontext()
        with autocast_off:
            B, Ns, _ = scene_coord0.shape
            inputs = self.in_proj(torch.cat([padded_scene_feat.float(), scene_coord0.float()], dim=-1))
            k = self.k_proj(inputs)  # (B, Ns, Ds)
            v = self.v_proj(inputs)  # (B, Ns, Ds)
            slots = self.slots_mu.expand(B, -1, -1)
            scale = self.slot_dim ** -0.5

            attn_point_to_slot = None
            mask_inf = (~scene_exists0).unsqueeze(1)  # (B, 1, Ns)
            for _ in range(self.iters):
                q = self.q_proj(slots)  # (B, K, Ds)
                logits = torch.einsum("bkd,bnd->bkn", q, k) * scale
                # Softmax across K slots for each point (Slot-Attention assignment)
                attn_point_to_slot = torch.softmax(logits, dim=1) * scene_exists0.unsqueeze(1).float()  # (B, K, Ns)
                weights = attn_point_to_slot / (attn_point_to_slot.sum(dim=-1, keepdim=True) + 1e-6)
                updates = torch.einsum("bkn,bnd->bkd", weights, v)
                slots = self.gru(
                    updates.reshape(B * self.K, self.slot_dim),
                    slots.reshape(B * self.K, self.slot_dim),
                ).view(B, self.K, self.slot_dim)

            slots = self.slot_attn(slots)
            slot_disp = self.out_head(slots).view(B, self.K, self.T_pred, 3).permute(0, 2, 1, 3)  # (B, Tp, K, 3)
            B_tilde = attn_point_to_slot.transpose(1, 2)                                          # (B, Ns, K)
            delta_fut = torch.einsum("bnk,btkx->btnx", B_tilde, slot_disp)
            delta_flow_m = torch.cat([delta_fut.new_zeros(B, 1, Ns, 3), delta_fut], dim=1)
            mu_flow_m = base_flow_m.float() + delta_flow_m

        return {
            "delta_flow_m": delta_flow_m,
            "mu_flow_m": mu_flow_m,
            "B_raw": B_tilde,
            "B_tilde": B_tilde,
        }
