"""
Innovation 3: Covariance-Explicit Action-Induced Stochastic Coupling (CE-ASC)
+ Full Suite of Equal-Budget (256D Latent Freedom, ~1.85M Params) Probabilistic Baselines.

Key Mathematical Guarantees of CE-ASC ('ce_asc'):
  1. Exact Center Preservation:
       r_{k,t} = sum_{e ni k} g_{e,t} L_{k,e,t} z_e,   z_e ~ N(0, I_4)
       Y_{i,t} = mu_{i,t} + sum_{k=1}^K B_tilde_{ik} r_{k,t}
     Since (B_tilde, g, L) depend ONLY on (P_0, A_{0:T}), E_z[Y | P_0, A] == mu identically!
     Stochastic heads can NEVER cheat by shifting the deterministic mean trajectory.

  2. Closed-Form Cross-Region Covariance:
     For any candidate interaction edge e = {j, k}, sharing persistent z_e induces
     instantaneous factor cross-covariance:
       Cov(r_{j,t}, r_{k,t} | P_0, A) = g_{e,t}^2 * L_{j,e,t} @ L_{k,e,t}^T  in R^{3 x 3}
     supporting co-moving rigid adhesion (rho -> +1), repulsive collision (rho -> -1),
     or asymmetric leader-follower contact (||L_j|| << ||L_k||) without hard-coded antisymmetry.
"""

from contextlib import nullcontext
from typing import Dict
import math
import torch
import torch.nn as nn


class CovarianceExplicitStochasticHead(nn.Module):
    def __init__(
        self,
        mode: str = "ce_asc",
        pw_dim: int = 256,
        factor_dim: int = 128,
        K: int = 32,
        num_edges: int = 64,
        edge_z_dim: int = 4,
        total_z_budget: int = 256,
        T_pred: int = 10,
        init_std_m: float = 0.004,
    ):
        super().__init__()
        self.mode = mode
        self.pw_dim = pw_dim
        self.factor_dim = factor_dim
        self.K = K
        self.num_edges = num_edges
        self.edge_z_dim = edge_z_dim
        self.total_z_budget = total_z_budget
        self.T_pred = T_pred
        self.init_std_m = init_std_m

        if mode in ("ce_asc", "directed_edge_indep", "ce_asc_resampled"):
            # (a) Raw-feature enrichment of factor states (u_seq comes from a frozen deterministic graph).
            self.raw_feat_proj = nn.Linear(pw_dim, factor_dim)
            # (b) Dedicated symmetric stochastic coupling gate g^stoch_{e,t} in (0,1). It is multiplied with the
            #     frozen deterministic gate, so the stochastic head can switch off edges whose endpoints should NOT
            #     share uncertainty (e.g. a moving tray vs. the static table) without touching the center mu.
            self.stoch_edge_gate = nn.Sequential(
                nn.Linear(factor_dim * 2 + 6, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.stoch_edge_gate[-1].bias)
            # (c) Directional endpoint response network -> L in R^{6 x d_e} (se(3) tangent twist: [d_omega; d_t])
            h_dim = 984
            self.endpoint_net = nn.Sequential(
                nn.Linear(factor_dim * 2 + 8, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, 6 * edge_z_dim),
            )
            self._init_small(self.endpoint_net[-1], init_std_m / math.sqrt(edge_z_dim))
            # Small angular twist prior (0.05x) so pure translation is clean at init and rotation activates only where needed
            with torch.no_grad():
                self.endpoint_net[-1].weight[: 3 * edge_z_dim].mul_(0.05)

        elif mode == "node_stochastic":
            # 32 nodes x 8D = 256D independent node latents + TAG-Graph message propagation (~1.40M params)
            self.node_z_dim = total_z_budget // K  # 8
            h_dim = 1088
            self.node_net = nn.Sequential(
                nn.Linear(factor_dim + 2, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, 3 * self.node_z_dim),
            )
            # Linear message-passing mixer preserves exact zero-mean E[Y] = mu!
            self.edge_prop_L = nn.Linear(3, 3, bias=False)
            nn.init.normal_(self.edge_prop_L.weight, mean=0.0, std=0.1)
            self._init_small(self.node_net[-1], init_std_m / math.sqrt(self.node_z_dim))

        elif mode == "global_latent":
            # 256D global latent + Cross-Attention factor context (~1.40M params), linear in z_glob so E[Y]=mu
            h_dim = 688
            self.ctx_attn = nn.TransformerEncoderLayer(
                d_model=factor_dim, nhead=8, dim_feedforward=h_dim, batch_first=True
            )
            self.glob_loading = nn.Sequential(
                nn.Linear(factor_dim + 2, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.GELU(),
                nn.Linear(h_dim, 3 * total_z_budget),
            )
            self._init_small(self.glob_loading[-1], init_std_m / math.sqrt(total_z_budget))

        elif mode == "low_rank":
            # Unconstrained rank-256 conditional Gaussian head without graph topology (~1.40M params)
            h_dim = 800
            self.lowrank_net = nn.Sequential(
                nn.Linear(factor_dim + 2, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, 3 * total_z_budget),
            )
            self._init_small(self.lowrank_net[-1], init_std_m / math.sqrt(total_z_budget))

        elif mode == "heteroscedastic_point":
            # Unlocked per-point, per-timestep 3D independent Gaussian (~1.40M params), rho_ij == 0
            h_dim = 1024
            self.point_std_net = nn.Sequential(
                nn.Linear(pw_dim + 3 * T_pred + 3, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Linear(h_dim, 3 * T_pred),
            )
            nn.init.zeros_(self.point_std_net[-1].weight)
            nn.init.constant_(self.point_std_net[-1].bias, math.log(init_std_m))

        else:
            raise ValueError(f"Unsupported stochastic head mode: {mode}")

    @staticmethod
    def _init_small(layer: nn.Linear, std: float) -> None:
        nn.init.normal_(layer.weight, mean=0.0, std=std)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def _edge_responses(
        self,
        graph_out: Dict[str, torch.Tensor],
        B_tilde: torch.Tensor = None,
        padded_scene_feat: torch.Tensor = None,
    ):
        """
        Shared by forward() and the closed-form covariance so both use EXACTLY the same tensors.
        Returns L_j, L_k: (B, Tp, E, 3, d_e) and effective gate g_eff: (B, Tp, E).
        All outputs depend only on (P_0, A) -> E_z[Y] == mu still holds exactly.
        """
        edge_index = graph_out["edge_index"]
        gates_det = graph_out["gates_seq"].float()
        u_seq = graph_out["u_seq"].float()
        c_traj = graph_out["c_traj_base"].float()
        c_fut = c_traj[:, 1:]
        dc_fut = c_fut - c_traj[:, :-1]
        B, Tp, K, Df = u_seq.shape
        E = edge_index.shape[1]

        if B_tilde is not None and padded_scene_feat is not None:
            Bw = B_tilde.float()
            mass = Bw.sum(dim=1).unsqueeze(-1) + 1e-5                                   # (B, K, 1)
            f_raw = torch.einsum("bnk,bnd->bkd", Bw, padded_scene_feat.float()) / mass  # (B, K, D)
            u_seq = u_seq + self.raw_feat_proj(f_raw).unsqueeze(1)

        idx_j = edge_index[:, :, 0].unsqueeze(1).expand(-1, Tp, -1)
        idx_k = edge_index[:, :, 1].unsqueeze(1).expand(-1, Tp, -1)
        u_j = torch.gather(u_seq, 2, idx_j.unsqueeze(-1).expand(-1, -1, -1, Df))
        u_k = torch.gather(u_seq, 2, idx_k.unsqueeze(-1).expand(-1, -1, -1, Df))
        rel_c = (
            torch.gather(c_fut, 2, idx_j.unsqueeze(-1).expand(-1, -1, -1, 3))
            - torch.gather(c_fut, 2, idx_k.unsqueeze(-1).expand(-1, -1, -1, 3))
        )
        rel_v = (
            torch.gather(dc_fut, 2, idx_j.unsqueeze(-1).expand(-1, -1, -1, 3))
            - torch.gather(dc_fut, 2, idx_k.unsqueeze(-1).expand(-1, -1, -1, 3))
        )
        tau = torch.linspace(1.0 / Tp, 1.0, Tp, device=u_seq.device, dtype=u_seq.dtype)
        tau_feat_e = torch.stack([tau, tau ** 2], dim=-1).view(1, Tp, 1, 2).expand(B, Tp, E, 2)

        # Symmetric in (j, k): swapping endpoints leaves g_stoch unchanged.
        g_stoch = torch.sigmoid(
            self.stoch_edge_gate(
                torch.cat([u_j + u_k, (u_j - u_k).abs(), rel_c.abs(), rel_v.abs()], dim=-1)
            ).squeeze(-1)
        )
        # Preserve exact zero-gate sparsity (gates_det=0 -> g_eff=0) while avoiding double-sigmoid vanishing:
        g_eff = gates_det.clamp(min=0.0).sqrt() * g_stoch

        L_j = self.endpoint_net(torch.cat([u_j, u_k, rel_c, rel_v, tau_feat_e], dim=-1)).view(B, Tp, E, 6, self.edge_z_dim)
        L_k = self.endpoint_net(torch.cat([u_k, u_j, -rel_c, -rel_v, tau_feat_e], dim=-1)).view(B, Tp, E, 6, self.edge_z_dim)
        # Dimensionless Lie-algebra conditioning: match angular (rad) & linear (m) gradient scales via char. radius 0.15m
        twist_scale = L_j.new_tensor([0.15, 0.15, 0.15, 1.0, 1.0, 1.0]).view(1, 1, 1, 6, 1)
        return L_j * twist_scale, L_k * twist_scale, g_eff

    @torch.no_grad()
    def compute_closed_form_edge_cross_cov(
        self,
        graph_out: Dict[str, torch.Tensor],
        B_tilde: torch.Tensor = None,
        padded_scene_feat: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Theorem 2: Analytical 6x6 se(3) tangent-space cross-covariance induced by each undirected
        contact edge e={j,k} at step t:
            Cov^{se(3)}_{j,k,e,t} = g_eff_{e,t}^2 * (L_{j,e,t} @ L_{k,e,t}^T)   shape: (B, T_pred, E, 6, 6)
        (Top-left 3x3: angular-angular; bottom-right 3x3: linear-linear; off-diagonals: wrench-twist coupling!)
        """
        assert self.mode == "ce_asc", "Closed-form edge cross-covariance applies to 'ce_asc' mode."
        L_j, L_k, g_eff = self._edge_responses(graph_out, B_tilde, padded_scene_feat)
        B, Tp, E = g_eff.shape
        g_sq = (g_eff ** 2).view(B, Tp, E, 1, 1)
        return g_sq * torch.matmul(L_j, L_k.transpose(-1, -2))

    def forward(
        self,
        mu_flow_m: torch.Tensor,          # (B, T, Ns, 3) deterministic center in meters
        scene_coord0: torch.Tensor,       # (B, Ns, 3)
        scene_exists0: torch.Tensor,      # (B, Ns) bool
        padded_scene_feat: torch.Tensor,  # (B, Ns, D)
        B_tilde: torch.Tensor = None,     # (B, Ns, K) required for factor-based modes
        graph_out: Dict[str, torch.Tensor] = None,
        num_samples: int = 16,
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if mu_flow_m.is_cuda else nullcontext()
        with autocast_off:
            mu = mu_flow_m.float()
            B, T, Ns, _ = mu.shape
            Tp = T - 1
            S = num_samples
            device = mu.device
            valid_pt = scene_exists0.view(B, 1, 1, Ns, 1).float()

            if self.mode == "heteroscedastic_point":
                flow_flat = mu[:, 1:].permute(0, 2, 1, 3).reshape(B, Ns, Tp * 3)
                log_std = self.point_std_net(
                    torch.cat([padded_scene_feat.float(), flow_flat, scene_coord0.float()], dim=-1)
                ).clamp(min=math.log(1e-4), max=math.log(0.5))
                std = log_std.exp().view(B, Ns, Tp, 3).permute(0, 2, 1, 3)  # (B, Tp, Ns, 3)
                # Persistent temporal noise per point (avoids unrealistic white-noise jitter)
                eps = torch.randn(B, S, 1, Ns, 3, device=device)
                r_points_fut = eps * std.unsqueeze(1) * valid_pt
                point_log_var_fut = (2.0 * log_std.view(B, Ns, Tp, 3).permute(0, 2, 1, 3)).mean(dim=-1, keepdim=True)
                pred_log_var = torch.cat([point_log_var_fut.new_zeros(B, 1, Ns, 1), point_log_var_fut], dim=1)
                r_factors = None

            else:
                assert B_tilde is not None and graph_out is not None, (
                    f"Factor-based stochastic mode '{self.mode}' requires B_tilde and graph_out."
                )
                B_w = B_tilde.float()
                edge_index = graph_out["edge_index"]
                gates_seq = graph_out["gates_seq"].float()
                u_seq = graph_out["u_seq"].float()
                c_traj = graph_out["c_traj_base"].float()
                c_fut = c_traj[:, 1:]
                dc_fut = c_fut - c_traj[:, :-1]
                K = u_seq.shape[2]
                Df = u_seq.shape[3]
                E = edge_index.shape[1]

                tau = torch.linspace(1.0 / Tp, 1.0, Tp, device=device, dtype=torch.float32)
                tau_feat_k = torch.stack([tau, tau ** 2], dim=-1).view(1, Tp, 1, 2).expand(B, Tp, K, 2)

                if self.mode in ("ce_asc", "directed_edge_indep", "ce_asc_resampled"):
                    L_j, L_k, g_eff = self._edge_responses(graph_out, B_w, padded_scene_feat)
                    g = g_eff.unsqueeze(1).unsqueeze(-1)  # (B, 1, Tp, E, 1)

                    if self.mode == "ce_asc":
                        # Persistent shared undirected edge latent z_e ~ N(0, I_4)
                        z_e = torch.randn(B, S, E, self.edge_z_dim, device=device)
                        contrib_j = g * torch.einsum("btexd,bsed->bstex", L_j, z_e)
                        contrib_k = g * torch.einsum("btexd,bsed->bstex", L_k, z_e)
                    elif self.mode == "ce_asc_resampled":
                        # Ablation: resample z_{e,t} independently at every step t
                        z_et = torch.randn(B, S, Tp, E, self.edge_z_dim, device=device)
                        contrib_j = g * torch.einsum("btexd,bsted->bstex", L_j, z_et)
                        contrib_k = g * torch.einsum("btexd,bsted->bstex", L_k, z_et)
                    else:
                        # Ablation: directed independent noise with exact 256D total budget (2D for j + 2D for k)
                        half = self.edge_z_dim // 2
                        z_split = torch.randn(B, S, E, self.edge_z_dim, device=device)
                        z_j = torch.cat([z_split[..., :half], torch.zeros_like(z_split[..., half:])], dim=-1) * math.sqrt(2.0)
                        z_k = torch.cat([torch.zeros_like(z_split[..., :half]), z_split[..., half:]], dim=-1) * math.sqrt(2.0)
                        contrib_j = g * torch.einsum("btexd,bsed->bstex", L_j, z_j)
                        contrib_k = g * torch.einsum("btexd,bsed->bstex", L_k, z_k)

                    r_factors = mu.new_zeros(B, S, Tp, K, 6)
                    idx_j_exp = edge_index[:, :, 0].view(B, 1, 1, E, 1).expand(-1, S, Tp, -1, 6)
                    idx_k_exp = edge_index[:, :, 1].view(B, 1, 1, E, 1).expand(-1, S, Tp, -1, 6)
                    r_factors.scatter_add_(3, idx_j_exp, contrib_j)
                    r_factors.scatter_add_(3, idx_k_exp, contrib_k)

                elif self.mode == "node_stochastic":
                    L_n = self.node_net(torch.cat([u_seq, tau_feat_k], dim=-1)).view(B, Tp, K, 3, self.node_z_dim)
                    z_n = torch.randn(B, S, K, self.node_z_dim, device=device)
                    r0 = torch.einsum("btkxd,bskd->bstkx", L_n, z_n)
                    idx_j_exp = edge_index[:, :, 0].view(B, 1, 1, E, 1).expand(-1, S, Tp, -1, 3)
                    idx_k_exp = edge_index[:, :, 1].view(B, 1, 1, E, 1).expand(-1, S, Tp, -1, 3)
                    g = gates_seq.unsqueeze(1).unsqueeze(-1)
                    rj = torch.gather(r0, 3, idx_j_exp)
                    rk = torch.gather(r0, 3, idx_k_exp)
                    r_factors = r0.clone()
                    r_factors.scatter_add_(3, idx_k_exp, g * self.edge_prop_L(rj))
                    r_factors.scatter_add_(3, idx_j_exp, g * self.edge_prop_L(rk))

                elif self.mode == "global_latent":
                    u_ctx = self.ctx_attn(u_seq.reshape(B * Tp, K, Df)).view(B, Tp, K, Df)
                    L_g = self.glob_loading(torch.cat([u_ctx, tau_feat_k], dim=-1)).view(B, Tp, K, 3, self.total_z_budget)
                    z_glob = torch.randn(B, S, self.total_z_budget, device=device)
                    r_factors = torch.einsum("btkxd,bsd->bstkx", L_g, z_glob)

                else:  # 'low_rank'
                    L_lr = self.lowrank_net(torch.cat([u_seq, tau_feat_k], dim=-1)).view(B, Tp, K, 3, self.total_z_budget)
                    z_lr = torch.randn(B, S, self.total_z_budget, device=device)
                    r_factors = torch.einsum("btkxd,bsd->bstkx", L_lr, z_lr)

                if r_factors.shape[-1] == 6:
                    # Exact first-order se(3) Jacobian projection via distributive cross-product identity:
                    # sum_k B_ik [d_t_k + d_omega_k x (x_i - p_k)] = (sum_k B_ik d_omega_k) x x_i + sum_k B_ik (d_t_k - d_omega_k x p_k)
                    pivots = graph_out.get("pivots", c_traj[:, 0]).float()               # (B, K, 3)
                    d_omega = r_factors[..., :3]                                         # (B, S, Tp, K, 3)
                    d_t = r_factors[..., 3:]                                             # (B, S, Tp, K, 3)
                    omega_cross_p = torch.cross(
                        d_omega, pivots.view(B, 1, 1, K, 3).expand_as(d_omega), dim=-1
                    )                                                                    # (B, S, Tp, K, 3)
                    omega_pt = torch.einsum("bnk,bstkx->bstnx", B_w, d_omega)            # (B, S, Tp, Ns, 3)
                    trans_eff_pt = torch.einsum("bnk,bstkx->bstnx", B_w, d_t - omega_cross_p)
                    r_points_fut = (
                        torch.cross(
                            omega_pt, scene_coord0.float().view(B, 1, 1, Ns, 3).expand_as(omega_pt), dim=-1
                        )
                        + trans_eff_pt
                    ) * valid_pt
                else:
                    r_points_fut = torch.einsum("bnk,bstkx->bstnx", B_w, r_factors) * valid_pt
                # Derive empirical marginal log_var (B, T, Ns, 1) for seamless compatibility with PointWorld confidence metrics
                var_fut = r_points_fut.var(dim=1, unbiased=False).mean(dim=-1, keepdim=True).clamp(1e-6, 1e2)
                pred_log_var = torch.cat([var_fut.new_zeros(B, 1, Ns, 1), var_fut.log()], dim=1)

            zeros_t0 = r_points_fut.new_zeros(B, S, 1, Ns, 3)
            r_points = torch.cat([zeros_t0, r_points_fut], dim=2)          # (B, S, T, Ns, 3)
            samples_flow_m = mu.unsqueeze(1) + r_points                    # (B, S, T, Ns, 3) meters

        return {
            "samples_flow_m": samples_flow_m,  # (B, S, T, Ns, 3) meters
            "r_points_m": r_points,            # (B, S, T, Ns, 3) zero-mean stochastic residual
            "r_factors": r_factors,            # (B, S, T_pred, K, 3) or None
            "pred_log_var": pred_log_var,      # (B, T, Ns, 1)
        }
