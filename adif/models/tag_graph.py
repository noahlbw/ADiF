"""
Innovation 2: Trajectory-Swept Action-Gated Interaction Graph (TAG-Graph).

Builds E=64 candidate undirected edges over K=32 overlapping dynamical factors by looking
across the ENTIRE predicted horizon (so objects initially far apart that collide at t=6
are connected!), enforcing a per-node max degree cap, and gating directed GRU message
passing at each timestep using explicit factor-to-robot-trajectory proximity and features.

Also supports clean controlled ablations:
  - graph_mode='tag_graph'    (Ours: swept min-distance edges + explicit robot-gated GRU)
  - graph_mode='static_graph' (Ablation: t=0 initial distance edges + static gate, no explicit robot step ctx)
  - graph_mode='random_graph' (Ablation: deterministic pseudo-random edges, tests geometric prior)
  - graph_mode='no_graph'     (Ablation: per-factor temporal GRU with robot ctx, zero inter-factor edges)
"""

from contextlib import nullcontext
from typing import Dict, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from adif.models.det_baselines import so3_exp_map


@torch.no_grad()
def select_candidate_edges(
    c_traj_base: torch.Tensor,   # (B, T, K, 3) meters
    num_edges: int = 64,
    max_degree: int = 6,
    mode: str = "swept",         # 'swept' | 'static_t0' | 'random'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Selects E undirected candidate edges {j < k} per batch item.
    Returns edge_index (B, E, 2) with j < k and edge_score_dist (B, E).
    """
    B, T, K, _ = c_traj_base.shape
    device = c_traj_base.device
    max_possible = K * (K - 1) // 2
    E = min(num_edges, max_possible)

    iu, ju = torch.triu_indices(K, K, offset=1, device=device)  # (496,) for K=32

    if mode == "swept":
        diff = c_traj_base.unsqueeze(3) - c_traj_base.unsqueeze(2)  # (B, T, K, K, 3)
        dist_mat = diff.norm(dim=-1).amin(dim=1)                    # (B, K, K) min over horizon
        pair_dists = dist_mat[:, iu, ju]                            # (B, 496)
    elif mode == "static_t0":
        c0 = c_traj_base[:, 0]                                      # (B, K, 3)
        dist_mat = torch.cdist(c0, c0)                              # (B, K, K)
        pair_dists = dist_mat[:, iu, ju]
    elif mode == "random":
        # Fixed per-scene geometric hash so forward pass stays deterministic during eval
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261205)
        perm = torch.randperm(max_possible, generator=gen).to(device)
        idx_sel = perm[:E]
        edges_single = torch.stack([iu[idx_sel], ju[idx_sel]], dim=-1)  # (E, 2)
        edge_idx_out = edges_single.unsqueeze(0).expand(B, -1, -1).contiguous()
        c0 = c_traj_base[:, 0]
        d0 = torch.cdist(c0, c0)[:, iu[idx_sel], ju[idx_sel]]
        return edge_idx_out, d0
    else:
        raise ValueError(f"Unknown edge selection mode: {mode}")

    sorted_order = pair_dists.argsort(dim=-1)  # (B, 496)
    iu_list, ju_list = iu.tolist(), ju.tolist()
    order_list = sorted_order.tolist()
    dists_list = pair_dists.tolist()

    edge_idx_cpu = []
    edge_dist_cpu = []
    for b in range(B):
        deg = [0] * K
        chosen = []
        chosen_d = []
        for idx in order_list[b]:
            u_node, v_node = iu_list[idx], ju_list[idx]
            if deg[u_node] < max_degree and deg[v_node] < max_degree:
                chosen.append((u_node, v_node))
                chosen_d.append(dists_list[b][idx])
                deg[u_node] += 1
                deg[v_node] += 1
                if len(chosen) == E:
                    break
        if len(chosen) < E:
            chosen_set = set(chosen)
            for idx in order_list[b]:
                pair = (iu_list[idx], ju_list[idx])
                if pair not in chosen_set:
                    chosen.append(pair)
                    chosen_d.append(dists_list[b][idx])
                    if len(chosen) == E:
                        break
        edge_idx_cpu.append(chosen)
        edge_dist_cpu.append(chosen_d)

    edge_idx_out = torch.tensor(edge_idx_cpu, dtype=torch.long, device=device)
    edge_dist_out = torch.tensor(edge_dist_cpu, dtype=torch.float32, device=device)
    return edge_idx_out, edge_dist_out


class TrajectorySweptInteractionGraph(nn.Module):
    def __init__(
        self,
        pw_dim: int = 256,
        factor_dim: int = 128,
        hidden_dim: int = 192,
        num_edges: int = 64,
        max_degree: int = 6,
        T_pred: int = 10,
        graph_mode: str = "tag_graph",  # 'tag_graph' | 'static_graph' | 'random_graph' | 'no_graph'
    ):
        super().__init__()
        assert graph_mode in ("tag_graph", "static_graph", "random_graph", "no_graph")
        self.pw_dim = pw_dim
        self.factor_dim = factor_dim
        self.hidden_dim = hidden_dim
        self.num_edges = num_edges
        self.max_degree = max_degree
        self.T_pred = T_pred
        self.graph_mode = graph_mode

        # Per-timestep 3D-distance-biased Factor-to-Robot Cross-Attention
        self.robot_kv_proj = nn.Sequential(
            nn.Linear(pw_dim + 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, factor_dim),
        )
        self.factor_q_proj = nn.Linear(factor_dim + 6, factor_dim)
        self.robot_attn_out = nn.Sequential(
            nn.Linear(factor_dim + 4, factor_dim),
            nn.LayerNorm(factor_dim),
            nn.GELU(),
            nn.Linear(factor_dim, factor_dim),
        )
        self.log_dist_decay = nn.Parameter(torch.tensor(1.5))

        # Symmetric undirected interaction gate g_{e,t} in (0, 1)
        self.edge_gate_mlp = nn.Sequential(
            nn.Linear(factor_dim * 2 + 9, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.edge_gate_mlp[-1].bias, -1.0)  # Sparse interaction prior

        # Directed factor-to-factor message network phi_{j -> k}
        self.dir_msg_mlp = nn.Sequential(
            nn.Linear(factor_dim * 3 + 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, factor_dim),
        )

        self.gru = nn.GRUCell(factor_dim, factor_dim)

        # Incremental se(3) Lie-algebra twist head: (d_omega in so(3), d_v in R^3) -> 6 DoF!
        self.motion_decoder = nn.Sequential(
            nn.Linear(factor_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),
        )
        # Strict zero initialization -> R = I, t = 0 -> exact 0.0 diff from PointWorld at step 0!
        nn.init.zeros_(self.motion_decoder[-1].weight)
        nn.init.zeros_(self.motion_decoder[-1].bias)

    def _compute_robot_step_ctx(
        self,
        c_traj_base: torch.Tensor,        # (B, T, K, 3)
        u_init: torch.Tensor,             # (B, K, Df)
        robot_coord_seq: torch.Tensor,    # (B, T, Nr, 3)
        robot_exists: torch.Tensor,       # (B, T, Nr) bool
        padded_robot_feat: torch.Tensor,  # (B, T, Nr, D)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_fut = c_traj_base[:, 1:]                          # (B, T_pred, K, 3)
        dc_fut = c_fut - c_traj_base[:, :-1]                # (B, T_pred, K, 3)
        r_fut = robot_coord_seq[:, 1:]                      # (B, T_pred, Nr, 3)
        r_vel = r_fut - robot_coord_seq[:, :-1]             # (B, T_pred, Nr, 3)
        rf_fut = padded_robot_feat[:, 1:]                   # (B, T_pred, Nr, D)
        re_fut = robot_exists[:, 1:]                        # (B, T_pred, Nr)

        # Subsample robot tokens if Nr > 64 to keep cross-attention fast & exact
        stride = max(1, r_fut.shape[2] // 64)
        r_sub = r_fut[:, :, ::stride]
        rv_sub = r_vel[:, :, ::stride]
        rf_sub = rf_fut[:, :, ::stride]
        re_sub = re_fut[:, :, ::stride]

        dists = torch.cdist(c_fut, r_sub)                   # (B, T_pred, K, Nr')
        dists_masked = dists.masked_fill(~re_sub.unsqueeze(2), 1e4)
        min_d, nearest_idx = dists_masked.min(dim=-1)       # (B, T_pred, K)
        min_d_clamped = min_d.clamp(max=5.0)

        nearest_xyz = torch.gather(r_sub, 2, nearest_idx.unsqueeze(-1).expand(-1, -1, -1, 3))
        rel_vec = (c_fut - nearest_xyz).clamp(-5.0, 5.0)
        has_any_robot = re_sub.any(dim=-1, keepdim=True).unsqueeze(-1).float()  # (B, T_pred, 1, 1)

        # 3D-Distance-Biased Cross-Attention: factor queries attend over full robot trajectory tokens
        q = self.factor_q_proj(
            torch.cat([u_init.unsqueeze(1).expand(-1, self.T_pred, -1, -1), c_fut, dc_fut], dim=-1)
        )                                                   # (B, Tp, K, Df)
        kv = self.robot_kv_proj(torch.cat([rf_sub, r_sub, rv_sub], dim=-1))  # (B, Tp, Nr', Df)
        decay = F.softplus(self.log_dist_decay)
        attn_logits = torch.matmul(q, kv.transpose(-1, -2)) / math.sqrt(self.factor_dim) - decay * dists.clamp(max=5.0)
        attn_logits = attn_logits.masked_fill(~re_sub.unsqueeze(2), -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1)         # (B, Tp, K, Nr')
        attended = torch.matmul(attn_w, kv)                 # (B, Tp, K, Df)

        act_ctx = self.robot_attn_out(
            torch.cat([attended, rel_vec, min_d_clamped.unsqueeze(-1)], dim=-1)
        ) * has_any_robot
        return act_ctx, min_d_clamped

    def forward(
        self,
        odf_out: Dict[str, torch.Tensor],
        scene_coord0: torch.Tensor,       # (B, Ns, 3)
        base_flow_m: torch.Tensor,        # (B, T, Ns, 3) meters
        robot_coord_seq: torch.Tensor,    # (B, T, Nr, 3)
        robot_exists: torch.Tensor,       # (B, T, Nr) bool
        padded_robot_feat: torch.Tensor,  # (B, T, Nr, D)
        padded_scene_feat: torch.Tensor = None,  # (B, Ns, D) optional for factor-gated local refinement
    ) -> Dict[str, torch.Tensor]:
        autocast_off = torch.autocast("cuda", enabled=False) if scene_coord0.is_cuda else nullcontext()
        with autocast_off:
            c_traj_base = odf_out["c_traj_base"].float()  # (B, T, K, 3)
            B_tilde = odf_out["B_tilde"].float()          # (B, Ns, K)
            c0 = odf_out["c0"].float()                    # (B, K, 3)
            pivots = odf_out.get("pivots", c0).float()    # (B, K, 3) adaptive hinge pivots p_k
            u = odf_out["u_init"].float()                 # (B, K, Df)
            B, K, Df = u.shape
            Ns = scene_coord0.shape[1]

            edge_sel_mode = (
                "static_t0" if self.graph_mode == "static_graph"
                else ("random" if self.graph_mode == "random_graph" else "swept")
            )
            edge_index, edge_min_dist = select_candidate_edges(
                c_traj_base, num_edges=self.num_edges, max_degree=self.max_degree, mode=edge_sel_mode
            )  # (B, E, 2)
            E = edge_index.shape[1]

            if self.graph_mode == "static_graph":
                # Static ablation: no explicit per-step robot proximity modulation
                act_ctx = u.new_zeros(B, self.T_pred, K, Df)
                rob_dist = u.new_ones(B, self.T_pred, K)
            else:
                act_ctx, rob_dist = self._compute_robot_step_ctx(
                    c_traj_base, u, robot_coord_seq.float(), robot_exists, padded_robot_feat.float()
                )

            idx_j = edge_index[:, :, 0]  # (B, E)
            idx_k = edge_index[:, :, 1]  # (B, E)
            batch_exp = torch.arange(B, device=u.device).unsqueeze(1)

            eye3 = torch.eye(3, device=u.device, dtype=u.dtype).view(1, 1, 3, 3)
            R_curr = eye3.expand(B, K, 3, 3).clone()
            t_curr = u.new_zeros(B, K, 3)

            u_seq, gates_seq, R_delta_seq, t_seq = [], [], [], []
            for t in range(self.T_pred):
                a_t = act_ctx[:, t]  # (B, K, Df)
                if self.graph_mode == "no_graph":
                    g_et = u.new_zeros(B, E)
                    agg = u.new_zeros(B, K, Df)
                else:
                    if self.graph_mode == "static_graph":
                        c_curr = c0
                        dc_curr = c0.new_zeros(B, K, 3)
                    else:
                        c_curr = c_traj_base[:, t + 1]
                        dc_curr = c_curr - c_traj_base[:, t]

                    rd_t = rob_dist[:, t]
                    u_j, u_k = u[batch_exp, idx_j], u[batch_exp, idx_k]
                    rel_c = c_curr[batch_exp, idx_j] - c_curr[batch_exp, idx_k]
                    rel_v = dc_curr[batch_exp, idx_j] - dc_curr[batch_exp, idx_k]

                    sym_geom = torch.cat(
                        [
                            rel_c.abs(),
                            rel_v.abs(),
                            torch.minimum(rd_t[batch_exp, idx_j], rd_t[batch_exp, idx_k]).unsqueeze(-1),
                            torch.maximum(rd_t[batch_exp, idx_j], rd_t[batch_exp, idx_k]).unsqueeze(-1),
                            rel_c.norm(dim=-1, keepdim=True),
                        ],
                        dim=-1,
                    )  # (B, E, 9)
                    gate_in = torch.cat([u_j + u_k, (u_j - u_k).abs(), sym_geom], dim=-1)
                    g_et = torch.sigmoid(self.edge_gate_mlp(gate_in).squeeze(-1))  # (B, E)

                    a_j, a_k = a_t[batch_exp, idx_j], a_t[batch_exp, idx_k]
                    m_j2k = g_et.unsqueeze(-1) * self.dir_msg_mlp(
                        torch.cat([u_j, u_k, a_j, rel_c, rel_v], dim=-1)
                    )
                    m_k2j = g_et.unsqueeze(-1) * self.dir_msg_mlp(
                        torch.cat([u_k, u_j, a_k, -rel_c, -rel_v], dim=-1)
                    )

                    agg = u.new_zeros(B, K, Df)
                    agg.scatter_add_(1, idx_k.unsqueeze(-1).expand(-1, -1, Df), m_j2k)
                    agg.scatter_add_(1, idx_j.unsqueeze(-1).expand(-1, -1, Df), m_k2j)

                u = self.gru((a_t + agg).reshape(B * K, Df), u.reshape(B * K, Df)).view(B, K, Df)
                u_seq.append(u)
                gates_seq.append(g_et)

                # Incremental SE(3) Lie-algebra twist integration: R_t = exp(d_omega) R_{t-1}, t_t = t_{t-1} + d_v
                twist = self.motion_decoder(u)                                 # (B, K, 6)
                d_omega = twist[:, :, :3].clamp(-0.5, 0.5)
                d_v = twist[:, :, 3:]
                R_curr = torch.matmul(so3_exp_map(d_omega), R_curr)            # (B, K, 3, 3) in SO(3)
                t_curr = t_curr + d_v                                          # (B, K, 3)
                R_delta_seq.append(R_curr - eye3)
                t_seq.append(t_curr)

            u_seq = torch.stack(u_seq, dim=1)               # (B, T_pred, K, Df)
            gates_seq = torch.stack(gates_seq, dim=1)       # (B, T_pred, E)
            R_delta_seq = torch.stack(R_delta_seq, dim=1)   # (B, T_pred, K, 3, 3)
            t_seq = torch.stack(t_seq, dim=1)               # (B, T_pred, K, 3)

            # Exact rigid-articulated Linear Blend Skinning around learnable pivots p_k
            rel_pt = scene_coord0.float().unsqueeze(2) - pivots.unsqueeze(1)   # (B, Ns, K, 3)
            rot_term = torch.einsum("btkxy,bnky->btnkx", R_delta_seq, rel_pt)
            factor_disp = t_seq.unsqueeze(2) + rot_term                        # (B, T_pred, Ns, K, 3)
            delta_fut_m = torch.einsum("bnk,btnkx->btnx", B_tilde, factor_disp)  # (B, T_pred, Ns, 3)

            delta_flow_m = torch.cat([delta_fut_m.new_zeros(B, 1, Ns, 3), delta_fut_m], dim=1)
            mu_flow_m = base_flow_m.float() + delta_flow_m                     # (B, T, Ns, 3) meters

        return {
            "delta_flow_m": delta_flow_m,      # (B, T, Ns, 3) meters (exact 0 at init)
            "mu_flow_m": mu_flow_m,            # (B, T, Ns, 3) meters
            "edge_index": edge_index,          # (B, E, 2)
            "edge_min_dist": edge_min_dist,    # (B, E)
            "gates_seq": gates_seq,            # (B, T_pred, E)
            "u_seq": u_seq,                    # (B, T_pred, K, Df)
            "pivots": pivots,                  # (B, K, 3) adaptive hinge pivots p_k
            "c_traj_base": c_traj_base,        # (B, T, K, 3)
        }
