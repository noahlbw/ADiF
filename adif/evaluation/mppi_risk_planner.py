"""
E5 Downstream Embodied Planning Module: Uncertainty-Aware Risk-Sensitive CVaR-MPPI Planner.

Demonstrates why joint cross-region covariance (CE-ASC) matters for embodied manipulation
(e.g., pushing a tray carrying an object without relative slip or secondary collision):
  J(A) = E_{s}[ J_task(Y^(s), A) ] + eta * CVaR_alpha( J_task(Y^(s), A) )
"""

from typing import Callable, Dict, Tuple
import torch


class RiskSensitiveMPPIPlanner:
    """
    Model Predictive Path Integral (MPPI) controller with Conditional Value-at-Risk (CVaR)
    tail-cost penalization over ADiF's S correlated 3D point-flow samples.
    """

    def __init__(
        self,
        horizon: int = 10,
        action_dim: int = 7,
        num_action_candidates: int = 64,
        num_world_samples: int = 16,
        temperature: float = 0.1,
        noise_std: float = 0.03,
        cvar_alpha: float = 0.25,
        risk_weight_eta: float = 1.0,
    ):
        self.horizon = horizon
        self.action_dim = action_dim
        self.K_act = num_action_candidates
        self.S_world = num_world_samples
        self.temperature = temperature
        self.noise_std = noise_std
        self.cvar_alpha = cvar_alpha
        self.risk_weight_eta = risk_weight_eta

    @staticmethod
    def compute_cvar(sample_costs: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
        """
        Computes upper-tail CVaR_alpha across S world samples.
        sample_costs: (K_act, S_world) -> returns (K_act,) mean of worst ceil(alpha * S) samples.
        """
        K_act, S = sample_costs.shape
        k_tail = max(1, int(round(alpha * S)))
        worst_costs, _ = torch.topk(sample_costs, k=k_tail, dim=-1, largest=True)
        return worst_costs.mean(dim=-1)

    @staticmethod
    def relative_slip_and_goal_cost(
        samples_scene_flows: torch.Tensor,  # (K_act, S, T, Ns, 3) meters
        carrier_mask: torch.Tensor,         # (Ns,) bool (e.g., tray / primary object A)
        cargo_mask: torch.Tensor,           # (Ns,) bool (e.g., cup / stacked box B on A)
        goal_xyz: torch.Tensor,             # (3,) target centroid for carrier at T-1
        slip_penalty: float = 5.0,
    ) -> torch.Tensor:
        """
        Canonical coupled-manipulation cost function:
          - Reach goal_xyz with carrier object A at final step T-1,
          - Penalize relative displacement slip |(X_{B,t} - X_{B,0}) - (X_{A,t} - X_{A,0})|!
        Notice: A model that underestimates or mis-correlates Cov(Delta_A, Delta_B) produces
        completely wrong tail CVaR slip estimates!
        """
        disp = samples_scene_flows[:, :, 1:] - samples_scene_flows[:, :, :1]  # (K, S, Tp, Ns, 3)
        disp_carrier = disp[:, :, :, carrier_mask].mean(dim=3)                # (K, S, Tp, 3)
        disp_cargo = disp[:, :, :, cargo_mask].mean(dim=3)                    # (K, S, Tp, 3)

        rel_slip = (disp_cargo - disp_carrier).norm(dim=-1).amax(dim=-1)      # (K, S) max slip over horizon
        final_carrier_pos = samples_scene_flows[:, :, -1, carrier_mask].mean(dim=2)  # (K, S, 3)
        goal_dist = (final_carrier_pos - goal_xyz.view(1, 1, 3)).norm(dim=-1)        # (K, S)

        return goal_dist + slip_penalty * rel_slip                            # (K, S)

    @torch.no_grad()
    def plan_step(
        self,
        nominal_actions: torch.Tensor,  # (T_pred, action_dim)
        rollout_cost_fn: Callable[[torch.Tensor, int], torch.Tensor],
        use_risk_cvar: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Executes one MPPI optimization iteration.
        `rollout_cost_fn(candidate_actions, S_world)` maps `(K_act, T_pred, action_dim)`
        to sample-wise task costs `(K_act, S_world)`.
        """
        device = nominal_actions.device
        noise = torch.randn(self.K_act, self.horizon, self.action_dim, device=device) * self.noise_std
        noise[0].zero_()  # Keep pure nominal trajectory as candidate 0
        candidates = nominal_actions.unsqueeze(0) + noise                     # (K_act, H, D_a)

        sample_costs = rollout_cost_fn(candidates, self.S_world)              # (K_act, S_world)
        mean_cost = sample_costs.mean(dim=-1)                                 # (K_act,)
        cvar_cost = self.compute_cvar(sample_costs, alpha=self.cvar_alpha)    # (K_act,)

        if use_risk_cvar and self.risk_weight_eta > 0.0:
            total_obj = mean_cost + self.risk_weight_eta * cvar_cost
        else:
            total_obj = mean_cost

        shifted = total_obj - total_obj.min()
        weights = torch.softmax(-shifted / max(self.temperature, 1e-5), dim=0)  # (K_act,)
        updated_actions = torch.einsum("k,khd->hd", weights, candidates)

        return updated_actions, {
            "mppi/best_total_cost": float(total_obj.min().item()),
            "mppi/best_mean_cost": float(mean_cost.min().item()),
            "mppi/best_cvar_cost": float(cvar_cost.min().item()),
        }
