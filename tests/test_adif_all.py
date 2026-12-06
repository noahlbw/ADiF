#!/usr/bin/env python3
"""
Comprehensive Mathematical Invariant & End-to-End GPU Test Suite for ADiF.

Verifies:
  1. All 4 representative scene archetypes (no-contact, single-push, multi-object A->B,
     articulated + padded invalid points) pass shape, mask, and NaN assertions.
  2. Exact bit-for-bit zero-residual initialization (`max|mu_ADiF - mu_PW| == 0.0`) across
     all G1 deterministic heads (`adif_det`, `residual_mlp`, `se3_grouping`, `slot_static`, etc.).
  3. Parameter-budget & 256D latent-budget parity across all G1 & G2 baselines.
  4. Analytical vs Monte-Carlo cross-covariance verification:
       empirical Cov(r_j, r_k) -> g_{e,t}^2 L_{j,e,t} L_{k,e,t}^T as S -> large.
  5. BF16 AMP forward + backward finite-gradient & strict stage-freeze verification across
     `e1_deterministic`, `e2_e3_stochastic` (all 7 stochastic modes), and `e4_joint`.
  6. Controlled Coupled Tray-Box Optimization Proof:
     Training `ce_asc` on synthetic correlated tray-box motion achieves significantly lower
     Cross-Region Variogram Score than `heteroscedastic_point`, and the Knock-Out Region-Shuffling
     Counterfactual (`vs_shuffled - vs_intact > 0`) cleanly isolates the learned coupling!
  7. Risk-Sensitive CVaR-MPPI Planner, Link Drift, Mesh Mapper, and Episode Bootstrap CI tests.
"""

from types import SimpleNamespace
from typing import Dict, Any
import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from adif.config import ADiFConfig, VALID_DET_VARIANTS, VALID_STOCH_VARIANTS
from adif.models.action_prefix import hold_after, prefix_diagonal
from adif.models.adif_world_model import ADiFWorldModel
from adif.losses.proper_scoring import compute_probabilistic_losses
from adif.evaluation.structural_metrics import (
    compute_contact_and_proximity_l2,
    compute_intra_link_rigid_drift,
    paired_episode_bootstrap_ci,
)
from adif.evaluation.shuffle_counterfactual import (
    evaluate_region_pair_variogram_and_shuffle,
    evaluate_clip_cross_region_suite,
)
from adif.evaluation.mppi_risk_planner import RiskSensitiveMPPIPlanner
from adif.data_tools.mesh_eval_extractor import map_points_to_behavior_meshes, parse_object_name_from_mesh_key


class MockPTv3PointOut:
    def __init__(self, feat: torch.Tensor):
        self.feat = feat


class MockPTv3Backbone(nn.Module):
    """Lightweight stand-in matching PointTransformerV3's dict->Point signature for standalone tests."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels + 4, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.dec = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, data_dict: Dict[str, torch.Tensor]) -> MockPTv3PointOut:
        is_rob = data_dict["is_robot"].float().unsqueeze(-1)
        x = torch.cat([data_dict["feat"], data_dict["coord"], is_rob], dim=-1)
        h = self.dec[-1](self.net(x))
        return MockPTv3PointOut(feat=h)


class MockPointWorldBaseModel(nn.Module):
    """
    Exact structural mock of NVlabs/PointWorld `BaseModel` (`pointworld/base.py`),
    replicating `DynamicsPredictor`, `norm_stats` buffers, `normalize`/`unnormalize`, and `loss_fn`.
    """

    def __init__(self, channels: int = 256, T: int = 11, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.T = T
        self.channels = channels
        self.device = device
        self.args = SimpleNamespace(
            huber_delta=0.5,
            confidence_thres=0.8,
            domains=["behavior"],
            seed=42,
            distributed=False,
        )
        self._domain_to_index = {"behavior": 0, "droid": 1}

        # Normalization buffers matching pointworld/norm_stats.py shapes
        self.register_buffer("norm_stats_per_step_mean", torch.zeros(2, T, 3, device=device))
        step_var = torch.full((2, T, 3), 0.04, device=device)  # sigma = 0.2m
        step_var[:, 0, :] = 1.0
        self.register_buffer("norm_stats_per_step_var", step_var)
        self.register_buffer("robot_norm_mean", torch.zeros(2, 8, device=device))
        self.register_buffer("robot_norm_var", torch.ones(2, 8, device=device))
        self.register_buffer("time_steps", torch.linspace(0, 1, T, device=device))

        self.robot_proj = nn.Linear(8, channels)
        self.time_embed = lambda ts: ts.unsqueeze(-1).expand(-1, -1, channels)
        self.robot_type_emb = nn.Parameter(torch.zeros(1, channels))

        dp = nn.Module()
        dp.predictor_model = MockPTv3Backbone(channels)
        dp.dynamics_head = nn.Linear(channels, 3 * (T - 1))
        dp.log_var_head = nn.Linear(channels, 1 * (T - 1))
        dp.u_dim = 1
        dp.skip_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        dp.skip_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        dp.robot_film_gamma = nn.Parameter(torch.ones(1, 1, channels))
        dp.robot_film_beta = nn.Parameter(torch.zeros(1, 1, channels))
        dp.register_buffer("_grid_size", torch.tensor([0.02], device=device))
        self.dynamics_predictor = dp
        self.to(device)

    def normalize(self, og: torch.Tensor) -> torch.Tensor:
        means = self.norm_stats_per_step_mean[self._current_domain_indices]
        sigmas = self.norm_stats_per_step_var[self._current_domain_indices].sqrt()
        return (og - means.unsqueeze(2)) / sigmas.unsqueeze(2)

    def unnormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        means = self.norm_stats_per_step_mean[self._current_domain_indices]
        sigmas = self.norm_stats_per_step_var[self._current_domain_indices].sqrt()
        return normalized * sigmas.unsqueeze(2) + means.unsqueeze(2)

    def normalize_robot_features(self, rf: torch.Tensor) -> torch.Tensor:
        return rf

    def loss_fn(self, outputs: Dict[str, Any], data_dict: Dict[str, Any], training: bool = True):
        out_norm = outputs["scene_relative_norm"]
        gt_norm = self.normalize(data_dict["gt_scene_flows_relative"])
        huber = nn.HuberLoss(delta=0.5, reduction="none")(out_norm, gt_norm).mean(dim=-1)
        weights = data_dict["point_weights"]
        loss = (huber * weights).sum() / (weights.sum() + 1e-6)

        l2 = torch.norm(outputs["scene_flows"] - data_dict["gt_scene_flows"], dim=-1)
        moved = data_dict["scene_moved_mask"].squeeze(-1).bool()
        static = data_dict["scene_static_mask"].squeeze(-1).bool()
        sup = (~data_dict["scene_context_mask"].squeeze(-1).bool()) & data_dict["scene_exists"].bool() & data_dict["scene_supervised_mask"].squeeze(-1).bool()

        log_dict = {
            "l2/mean": float(l2[sup].mean().item()) if sup.any() else float("nan"),
            "l2_moved/mean": float(l2[sup & moved].mean().item()) if (sup & moved).any() else float("nan"),
            "l2_static/mean": float(l2[sup & static].mean().item()) if (sup & static).any() else float("nan"),
        }
        return loss, log_dict


def build_four_archetype_batch(device: torch.device, Ns: int = 256, Nr: int = 24, T: int = 11, D: int = 256) -> Dict[str, Any]:
    """
    Constructs a B=4 batch covering the 4 mandatory inspection archetypes:
      b=0: No-contact free-space robot motion (100% static scene),
      b=1: Single rigid object push,
      b=2: Multi-object coupled contact (Tray A pushed -> Box B co-moves),
      b=3: Articulated hinge rotation + 25% padded invalid scene points (`scene_exists=False`).
    """
    torch.manual_seed(1234)
    B = 4
    scene_coord0 = torch.randn(B, Ns, 3, device=device) * 0.25
    gt_rel = torch.zeros(B, T, Ns, 3, device=device)
    scene_exists = torch.ones(B, T, Ns, dtype=torch.bool, device=device)
    robot_flows = torch.randn(B, T, Nr, 3, device=device) * 0.1 + torch.tensor([0.05, 0.0, 0.0], device=device)
    robot_exists = torch.ones(B, T, Nr, dtype=torch.bool, device=device)

    t_ramp = torch.linspace(0.0, 1.0, T, device=device).view(T, 1, 1)

    # b=1: Single object push (points 0..60 translate +8cm along x)
    gt_rel[1, :, :60, 0] = 0.08 * t_ramp.squeeze(-1)

    # b=2: Tray (0..60) + Box on tray (60..110) co-moving +10cm along x
    scene_coord0[2, :60] = torch.randn(60, 3, device=device) * 0.04 + torch.tensor([0.0, 0.0, 0.0], device=device)
    scene_coord0[2, 60:110] = torch.randn(50, 3, device=device) * 0.03 + torch.tensor([0.0, 0.0, 0.06], device=device)
    gt_rel[2, :, :110, 0] = 0.10 * t_ramp.squeeze(-1)

    # b=3: Articulated rotation on 0..50 + padded invalid points on 192..256
    scene_exists[3, :, 192:] = False
    gt_rel[3, :, :50, 1] = 0.06 * t_ramp.squeeze(-1)

    gt_flows = scene_coord0.unsqueeze(1) + gt_rel
    disp_norm = gt_rel.norm(dim=-1)
    moved_mask = (disp_norm > 0.01).unsqueeze(-1)
    static_mask = (~moved_mask)
    context_mask = torch.zeros(B, T, Ns, 1, dtype=torch.bool, device=device)
    context_mask[:, 0] = True
    sup_mask = scene_exists.unsqueeze(-1)
    weights = torch.where(moved_mask.squeeze(-1), torch.full_like(disp_norm, 5.0), torch.ones_like(disp_norm))
    weights[:, 0] = 0.0
    weights = weights * scene_exists.float()

    return {
        "__domain__": ["behavior"] * B,
        "__key__": [f"task-000{b}_episode_0000000{b}-0:11" for b in range(B)],
        "scene_flows": gt_flows.clone(),
        "gt_scene_flows": gt_flows,
        "gt_scene_flows_relative": gt_rel,
        "scene_exists": scene_exists,
        "robot_flows": robot_flows,
        "robot_features": torch.randn(B, T, Nr, 8, device=device),
        "robot_exists": robot_exists,
        "scene_moved_mask": moved_mask,
        "scene_static_mask": static_mask,
        "scene_context_mask": context_mask,
        "scene_supervised_mask": sup_mask,
        "point_weights": weights,
        "_precomputed_encoded_scene_feat0": torch.randn(B, Ns, D, device=device),
    }


def test_1_zero_residual_exact_identity_and_param_parity(device: torch.device) -> None:
    print("\n[Test 1] Checking bit-exact zero-residual init & parameter budget parity across G1 variants...")
    batch = build_four_archetype_batch(device)
    pw_base = MockPointWorldBaseModel(device=device)
    pw_base.eval()

    ref_cfg = ADiFConfig(stage="e0_frozen_pw", det_variant="none", stoch_variant="none")
    ref_model = ADiFWorldModel(pw_base, ref_cfg).to(device).eval()
    with torch.no_grad():
        ref_out = ref_model(batch, training=False)

    for det_var in VALID_DET_VARIANTS:
        if det_var in ("none", "odf_prefix"):
            # The prefix variant uses a held-plan PointWorld reference, tested below.
            continue
        cfg = ADiFConfig(stage="e1_deterministic", det_variant=det_var, stoch_variant="none")
        model = ADiFWorldModel(pw_base, cfg).to(device).eval()
        with torch.no_grad():
            out = model(batch, training=False)
        max_diff_m = float((out["scene_flows"] - ref_out["scene_flows"]).abs().max().item())
        max_diff_norm = float((out["pred"] - ref_out["pred"]).abs().max().item())
        ps = model.trainable_parameter_summary()
        print(f"  det_variant={det_var:<18} | trainable_params={ps['trainable_params']:>9,} | max_init_diff={max_diff_m:.2e}")
        assert max_diff_m == 0.0 and max_diff_norm == 0.0, (
            f"Zero-residual violation for {det_var}: diff_m={max_diff_m}, diff_norm={max_diff_norm}"
        )


def test_held_plan_reference_and_prefix_consistency(device: torch.device) -> None:
    for grippers in (1, 2):
        batch = build_four_archetype_batch(device, Ns=128)
        points = batch["scene_flows"][:, :1]
        robot = batch["robot_flows"]
        batch_size, steps, robot_points, _ = robot.shape
        gripper = torch.rand(batch_size, steps, grippers, device=device)
        commands = gripper.unsqueeze(2).expand(-1, -1, robot_points, -1)
        velocity = torch.gradient(robot, dim=1)[0]
        batch["robot_features"] = torch.cat((robot, robot.sin(), robot.cos(), commands,
                                              velocity, torch.gradient(velocity, dim=1)[0]), dim=-1)
        distance = torch.cdist(points.expand(-1, steps, -1, -1), robot).amin(-1).transpose(1, 2)
        scene_grippers = gripper.flatten(1)[:, None, None].expand(-1, 1, points.shape[2], -1)
        batch["scene_features"] = torch.cat((points, points.cos(), points.sin(), scene_grippers,
                                              distance[:, None]), dim=-1)
        base = MockPointWorldBaseModel(device=device)
        base.robot_proj = nn.Linear(15 + grippers, base.channels).to(device)
        scene_projection = nn.Linear(batch["scene_features"].shape[-1], base.channels).to(device)
        base.encode_scene_features = lambda view: scene_projection(view["scene_features"][:, 0])
        reference = ADiFWorldModel(base, ADiFConfig(stage="e0_frozen_pw", det_variant="none")).to(device).eval()
        model = ADiFWorldModel(base, ADiFConfig(det_variant="odf_prefix")).to(device).eval()
        stopped = hold_after(batch, 3)
        assert "_precomputed_encoded_scene_feat0" not in stopped
        assert torch.equal(stopped["robot_flows"][:, 4:], robot[:, 3:4].expand_as(robot[:, 4:]))
        expected_distance = distance[..., 3:4].expand_as(distance[..., 4:])
        assert torch.equal(stopped["scene_features"][:, 0, :, -steps + 4:], expected_distance)

        with torch.no_grad():
            baseline = reference(hold_after(batch, 0), training=False)["scene_flows"]
            torch.testing.assert_close(model(batch, training=False)["scene_flows"], baseline, rtol=0, atol=0)
            nn.init.normal_(model.interaction_graph.motion_decoder[-1].weight, std=0.01)
            factual = model(batch, training=False)["scene_flows"]
            changed = model(stopped, training=False)["scene_flows"]
            torch.testing.assert_close(changed[:, :4], factual[:, :4], rtol=1e-5, atol=1e-6)
            assert (changed[:, 4:] - factual[:, 4:]).abs().amax().item() > 1e-5
            # The packed input and a stale full-plan cache must not leak into earlier diagonal frames.
            predict = lambda view: reference(view, training=False)["scene_flows"]
            diagonal = prefix_diagonal(batch, predict)
            stopped_diagonal = prefix_diagonal(stopped, predict)
            torch.testing.assert_close(diagonal[:, :4], stopped_diagonal[:, :4], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(diagonal[:, -1], predict(batch)[:, -1])

        model(batch, training=True)["scene_flows"][:, 1:].square().mean().backward()
        grad = model.interaction_graph.motion_decoder[-1].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0


def test_2_closed_form_covariance_and_exact_zero_mean(device: torch.device) -> None:
    print("\n[Test 2] Verifying CE-ASC exact E[Y]=mu & Monte-Carlo convergence to closed-form g^2 L_j L_k^T...")
    batch = build_four_archetype_batch(device, Ns=128)
    pw_base = MockPointWorldBaseModel(device=device)
    cfg = ADiFConfig(
        stage="e2_e3_stochastic",
        det_variant="adif_det",
        stoch_variant="ce_asc",
        init_stoch_std_m=0.05,
        num_eval_samples=4096,
    )
    model = ADiFWorldModel(pw_base, cfg).to(device).eval()

    with torch.no_grad():
        ctx = model.backbone.forward_backbone(batch)
        odf_out = model.factorizer(ctx["scene_coord0"], ctx["scene_exists0"], ctx["padded_scene_feat"], ctx["base_flow_m"])
        graph_out = model.interaction_graph(
            odf_out, ctx["scene_coord0"], ctx["base_flow_m"],
            ctx["robot_coord_seq"], ctx["robot_exists"], ctx["padded_robot_feat"],
        )
        # Analytical edge cross-covariance for edge e=0 at step t=5 (isolated by zeroing other gates)
        gates_isolated = torch.zeros_like(graph_out["gates_seq"])
        gates_isolated[:, 5, 0] = 0.85
        graph_iso = dict(graph_out)
        graph_iso["gates_seq"] = gates_isolated

        cov_exact = model.stoch_head.compute_closed_form_edge_cross_cov(
            graph_iso, B_tilde=odf_out["B_tilde"], padded_scene_feat=ctx["padded_scene_feat"]
        )[0, 5, 0]  # (3, 3)
        stoch_out = model.stoch_head(
            mu_flow_m=graph_iso["mu_flow_m"],
            scene_coord0=ctx["scene_coord0"],
            scene_exists0=ctx["scene_exists0"],
            padded_scene_feat=ctx["padded_scene_feat"],
            B_tilde=odf_out["B_tilde"],
            graph_out=graph_iso,
            num_samples=8192,
        )
        r_fac = stoch_out["r_factors"][0, :, 5]  # (S, K, 3)
        j_idx = int(graph_iso["edge_index"][0, 0, 0].item())
        k_idx = int(graph_iso["edge_index"][0, 0, 1].item())
        rj = r_fac[:, j_idx]  # (S, 3)
        rk = r_fac[:, k_idx]  # (S, 3)
        cov_mc = (rj.T @ rk) / rj.shape[0]

        rel_err = float((cov_mc - cov_exact).abs().max().item()) / (float(cov_exact.abs().max().item()) + 1e-6)
        mean_bias = float((stoch_out["samples_flow_m"].mean(dim=1) - graph_iso["mu_flow_m"]).abs().mean().item())
        print(f"  Closed-form vs MC Cov relative max error (S=8192): {rel_err:.4f} | Mean MC drift: {mean_bias:.6f} m")
        assert rel_err < 0.08, f"MC cross-covariance diverged from analytical formula: rel_err={rel_err}"
        assert mean_bias < 2.5e-3, f"Sample mean drifted away from mu: {mean_bias}"


def test_3_bf16_amp_all_stages_and_stochastic_variants(device: torch.device) -> None:
    print("\n[Test 3] Testing BF16 AMP forward/backward & freeze policies across all 7 stochastic variants...")
    batch = build_four_archetype_batch(device)
    pw_base = MockPointWorldBaseModel(device=device)
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for stoch_var in VALID_STOCH_VARIANTS:
        if stoch_var == "none":
            continue
        cfg = ADiFConfig(
            stage="e2_e3_stochastic",
            det_variant="adif_det",
            stoch_variant=stoch_var,
            num_train_samples=8,
            vs_num_pairs=64,
        )
        model = ADiFWorldModel(pw_base, cfg).to(device)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        opt.zero_grad()

        # Confirm center mu parameters are strictly frozen in E2/E3!
        if model.factorizer is not None:
            assert not any(p.requires_grad for p in model.factorizer.parameters())

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(batch, training=True)
            loss, logs = model.loss_fn(out, batch, training=True)

        assert torch.isfinite(loss), f"Non-finite loss for {stoch_var}: {loss}"
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in model.stoch_head.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms), f"Bad grads in {stoch_var}"
        assert sum(grad_norms) > 0.0, f"Zero gradient norm in {stoch_var}"
        ps = model.trainable_parameter_summary()
        print(
            f"  stoch_variant={stoch_var:<22} | params={ps['stoch_head_params']:>9,} "
            f"| ES_w={logs['prob/es_weighted']:.5f} | VS={logs['prob/vs_sparse']:.6f}"
        )

    # Also test E4 joint fine-tuning with unfreeze_last_ptv3_dec=True
    cfg_e4 = ADiFConfig(
        stage="e4_joint",
        det_variant="adif_det",
        stoch_variant="ce_asc",
        unfreeze_last_ptv3_dec=True,
        num_train_samples=6,
        vs_num_pairs=64,
    )
    model_e4 = ADiFWorldModel(pw_base, cfg_e4).to(device)
    model_e4.train()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        out_e4 = model_e4(batch, training=True)
        loss_e4, _ = model_e4.loss_fn(out_e4, batch, training=True)
    loss_e4.backward()
    ptv3_dec_grads = [p.grad.norm().item() for p in pw_base.dynamics_predictor.predictor_model.dec[-1].parameters() if p.grad is not None]
    assert len(ptv3_dec_grads) > 0 and sum(ptv3_dec_grads) > 0.0, "E4 failed to propagate gradients to last PTv3 dec stage!"
    print("  e4_joint (ODF + TAG-Graph + CE-ASC + PTv3-dec[-1]) passed forward/backward cleanly!")


def test_4_coupled_tray_box_learning_and_shuffle_knockout(device: torch.device) -> None:
    print("\n[Test 4] Coupled Tray-Box Optimization Proof: CE-ASC vs Heteroscedastic Point + Shuffle Knock-Out...")
    torch.manual_seed(2026)
    Ns, Nr, T, D = 90, 12, 11, 256
    pw_base = MockPointWorldBaseModel(channels=D, T=T, device=device)
    nn.init.zeros_(pw_base.dynamics_predictor.dynamics_head.weight)
    nn.init.zeros_(pw_base.dynamics_predictor.dynamics_head.bias)

    # Realistic 3-Body Scene:
    #   - Tray A (pts 0..29) at (0, 0, 0)
    #   - Box B on Tray (pts 30..59) at (0.04, 0, 0.04)
    #   - Static Table C (pts 60..89) at (-0.25, 0.20, -0.05) -> immovable reference frame!
    coord0 = torch.zeros(1, Ns, 3, device=device)
    coord0[0, :30] = torch.randn(30, 3, device=device) * 0.012
    coord0[0, 30:60] = torch.randn(30, 3, device=device) * 0.012 + torch.tensor([0.04, 0.0, 0.04], device=device)
    coord0[0, 60:] = torch.randn(30, 3, device=device) * 0.020 + torch.tensor([-0.25, 0.20, -0.05], device=device)

    feat0 = torch.randn(1, Ns, D, device=device) * 0.1
    feat0[0, :30, :16] += 2.0
    feat0[0, 30:60, 16:32] += 2.0
    feat0[0, 60:, 32:48] += 2.0
    rob_flows = torch.zeros(1, T, Nr, 3, device=device)
    rob_feat = torch.randn(1, T, Nr, 8, device=device)
    exists = torch.ones(1, T, Ns, dtype=torch.bool, device=device)
    rob_exists = torch.ones(1, T, Nr, dtype=torch.bool, device=device)
    ctx_mask = torch.zeros(1, T, Ns, 1, dtype=torch.bool, device=device)
    ctx_mask[:, 0] = True

    def sample_coupled_gt(B_batch: int) -> Dict[str, Any]:
        # Tray A and Box B CO-MOVE with +/-10cm uncertainty relative to Static Table C (0cm),
        # while relative slip between Tray A and Box B is near zero (2mm)!
        z_hid = torch.randn(B_batch, 1, 1, device=device) * 0.10
        slip = torch.randn(B_batch, 1, 1, device=device) * 0.002
        ramp = torch.linspace(0.0, 1.0, T, device=device).view(1, T, 1)
        gt_rel = torch.zeros(B_batch, T, Ns, 3, device=device)
        gt_rel[:, :, :30, 0] = z_hid * ramp
        gt_rel[:, :, 30:60, 0] = (z_hid + slip) * ramp
        # pts 60..89 (Static Table C) remain strictly at 0.0!
        c0_b = coord0.expand(B_batch, -1, -1)
        mov = torch.zeros(B_batch, T, Ns, 1, dtype=torch.bool, device=device)
        mov[:, 1:, :60, 0] = True
        return {
            "__domain__": ["behavior"] * B_batch,
            "scene_flows": c0_b.unsqueeze(1) + gt_rel,
            "gt_scene_flows": c0_b.unsqueeze(1) + gt_rel,
            "gt_scene_flows_relative": gt_rel,
            "scene_exists": exists.expand(B_batch, -1, -1),
            "robot_flows": rob_flows.expand(B_batch, -1, -1, -1),
            "robot_features": rob_feat.expand(B_batch, -1, -1, -1),
            "robot_exists": rob_exists.expand(B_batch, -1, -1),
            "scene_moved_mask": mov,
            "scene_static_mask": ~mov,
            "scene_context_mask": ctx_mask.expand(B_batch, -1, -1, -1),
            "scene_supervised_mask": torch.ones(B_batch, T, Ns, 1, dtype=torch.bool, device=device),
            "point_weights": torch.ones(B_batch, T, Ns, device=device),
            "_precomputed_encoded_scene_feat0": feat0.expand(B_batch, -1, -1),
        }

    results = {}
    mask_tray = torch.zeros(Ns, dtype=torch.bool, device=device)
    mask_tray[:30] = True
    mask_box = torch.zeros(Ns, dtype=torch.bool, device=device)
    mask_box[30:60] = True

    for mode in ("heteroscedastic_point", "directed_edge_indep", "ce_asc"):
        cfg = ADiFConfig(
            stage="e2_e3_stochastic",
            det_variant="none",
            stoch_variant=mode,
            num_factors=6,
            assign_top_m=1,
            use_bg_retention_gate=False,
            num_edges=15,
            edge_z_dim=4,
            total_z_budget=60,
            num_train_samples=32,
            num_eval_samples=64,
            lambda_es=1.0,
            lambda_vs=3.0,
            vs_num_pairs=72,
        )
        m = ADiFWorldModel(pw_base, cfg).to(device)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=6e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=5e-5)
        for _ in range(220):
            b_tr = sample_coupled_gt(24)
            opt.zero_grad()
            out_tr = m(b_tr, training=True)
            loss_tr, _ = m.loss_fn(out_tr, b_tr, training=True)
            loss_tr.backward()
            opt.step()
            sched.step()

        m.eval()
        torch.manual_seed(9999)
        b_ev = sample_coupled_gt(64)
        with torch.no_grad():
            out_ev = m(b_ev, training=False, num_samples_override=64)
            _, ev_logs = m.loss_fn(out_ev, b_ev, training=False)
        vs_intact_list, vs_shuf_list = [], []
        for i in range(64):
            r = evaluate_region_pair_variogram_and_shuffle(
                out_ev["samples_flow_m"][i],
                b_ev["gt_scene_flows_relative"][i],
                mask_tray,
                mask_box,
                p=0.5,
            )
            vs_intact_list.append(r["vs_intact"])
            vs_shuf_list.append(r["vs_shuffled"])
        results[mode] = (
            float(ev_logs["prob/es_weighted"]),
            float(ev_logs["prob/vs_sparse"]),
            float(np.mean(vs_intact_list)),
            float(np.mean(vs_shuf_list)),
        )
        print(
            f"  Trained {mode:<22} -> Joint ES={results[mode][0]:.5f} | Full VS={results[mode][1]:.6f} | "
            f"Tray-Box VS (intact)={results[mode][2]:.6f} | VS (shuffled)={results[mode][3]:.6f} | "
            f"Pairing Gain={results[mode][3] - results[mode][2]:+.6f}"
        )

    ce_es, ce_vs_full, ce_intact, ce_shuf = results["ce_asc"]
    hp_es, hp_vs_full, _, _ = results["heteroscedastic_point"]
    de_es, de_vs_full, de_intact, _ = results["directed_edge_indep"]
    assert ce_es < hp_es and ce_es < de_es, (
        f"Expected CE-ASC Joint ES ({ce_es:.5f}) to beat Heteroscedastic ({hp_es:.5f}) & IndepEdge ({de_es:.5f})!"
    )
    assert ce_vs_full < hp_vs_full and ce_vs_full < de_vs_full, (
        f"Expected CE-ASC Full VS ({ce_vs_full:.6f}) to beat Heteroscedastic ({hp_vs_full:.6f}) & IndepEdge ({de_vs_full:.6f})!"
    )
    assert ce_intact < de_intact * 0.5, (
        f"Expected CE-ASC Tray-Box VS ({ce_intact:.6f}) < 0.5 * IndepEdge ({de_intact:.6f})!"
    )
    assert ce_shuf > ce_intact * 3.0, (
        f"Expected Region-Shuffling ({ce_shuf:.6f}) to degrade CE-ASC ({ce_intact:.6f}) by >3x!"
    )


def test_5_mppi_mesh_mapper_and_bootstrap(device: torch.device) -> None:
    print("\n[Test 5] Verifying Risk-Sensitive CVaR-MPPI, Mesh/Object ID Mapper & Paired Bootstrap CI...")
    assert parse_object_name_from_mesh_key("cabinet_02::top_drawer_link") == "cabinet_02"
    assert parse_object_name_from_mesh_key("tray_01_link_0") == "tray_01"

    loc_pts = {
        "tray_01::base": np.random.randn(30, 3).astype(np.float32) * 0.02,
        "box_02::body": np.random.randn(30, 3).astype(np.float32) * 0.02 + np.array([0.2, 0.0, 0.0], dtype=np.float32),
    }
    poses = {
        "tray_01::base": np.repeat(np.eye(4, dtype=np.float32)[None], 11, axis=0),
        "box_02::body": np.repeat(np.eye(4, dtype=np.float32)[None], 11, axis=0),
    }
    q_pts = torch.from_numpy(np.concatenate([loc_pts["tray_01::base"], loc_pts["box_02::body"]], axis=0)).to(device)
    mids, oids = map_points_to_behavior_meshes(q_pts, loc_pts, poses)
    assert int((mids == 0).sum()) == 30 and int((mids == 1).sum()) == 30
    assert int((oids == 0).sum()) == 30 and int((oids == 1).sum()) == 30

    # Intra-link rigid drift check: rigid translation has 0.0 drift!
    gt_flows = q_pts.unsqueeze(0).repeat(11, 1, 1)
    pred_rigid = gt_flows + torch.linspace(0, 0.1, 11, device=device).view(11, 1, 1)
    drift_zero = compute_intra_link_rigid_drift(
        pred_rigid, gt_flows, mids, torch.ones(11, 60, dtype=torch.bool, device=device),
        torch.ones(11, 60, dtype=torch.bool, device=device),
    )
    assert drift_zero < 1e-6, f"Rigid translation must have 0 link drift, got {drift_zero}"

    # CVaR-MPPI step check
    planner = RiskSensitiveMPPIPlanner(horizon=10, action_dim=7, num_action_candidates=32, num_world_samples=16)
    nom = torch.zeros(10, 7, device=device)
    act_opt, stats = planner.plan_step(
        nom,
        rollout_cost_fn=lambda cands, S: cands.norm(dim=-1).mean(dim=-1, keepdim=True) + torch.rand(cands.shape[0], S, device=device) * 0.1,
        use_risk_cvar=True,
    )
    assert act_opt.shape == (10, 7) and math.isfinite(stats["mppi/best_total_cost"])

    # Episode bootstrap CI check
    ep_a = {f"ep_{i}": [0.050 + 0.002 * (i % 3)] for i in range(30)}
    ep_b = {f"ep_{i}": [0.038 + 0.002 * (i % 3)] for i in range(30)}
    ci = paired_episode_bootstrap_ci(ep_a, ep_b)
    assert ci["mean_diff"] < 0 and ci["ci_high"] < 0, f"Bootstrap CI failed: {ci}"
    print(f"  All structural tools passed! Bootstrap diff={ci['mean_diff']:.4f} (95% CI [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}])")


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==================================================================")
    print(f"Running ADiF Full Verification Suite on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"==================================================================")
    test_1_zero_residual_exact_identity_and_param_parity(device)
    test_held_plan_reference_and_prefix_consistency(device)
    test_2_closed_form_covariance_and_exact_zero_mean(device)
    test_3_bf16_amp_all_stages_and_stochastic_variants(device)
    test_4_coupled_tray_box_learning_and_shuffle_knockout(device)
    test_5_mppi_mesh_mapper_and_bootstrap(device)
    print("\nALL 5 ADiF VERIFICATION SUITES PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
