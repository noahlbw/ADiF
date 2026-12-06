"""
Unified ADiFWorldModel integrating:
  - Frozen (or partially unfrozen in E4) NVlabs/PointWorld BaseModel
  - Deterministic Refinement Branch (ODF + TAG-Graph or G1 Baselines)
  - Stochastic Residual Branch (CE-ASC or Equal-256D-Budget G2 Baselines)
  - Full compatibility with PointWorld's Trainer / Tester forward() and loss_fn() contracts!
"""

from typing import Any, Dict, Optional
import os
import torch
import torch.nn as nn

from adif.config import ADiFConfig
from adif.models.pw_backbone_hook import PointWorldBackboneHook
from adif.models.odf_factorizer import ActionAwareOverlappingFactorizer
from adif.models.action_prefix import hold_after, robot_features_to_date
from adif.models.tag_graph import TrajectorySweptInteractionGraph
from adif.models.det_baselines import (
    PointwiseResidualMLPHead,
    SE3RigidGroupingHead,
    SlotStaticFactorHead,
)
from adif.models.ce_asc_head import CovarianceExplicitStochasticHead
from adif.losses.proper_scoring import compute_probabilistic_losses
from adif.losses.regularizers import compute_factor_and_graph_regularizers


class ADiFWorldModel(nn.Module):
    """
    Drop-in world model wrapper around NVlabs/PointWorld BaseModel.

    Stage discipline (prevents attribution confounding!):
      - 'e0_frozen_pw':     Pure frozen PointWorld reproduction.
      - 'e1_deterministic': Freeze PointWorld; train deterministic head ONLY with official PW loss + regularizers.
      - 'e2_e3_stochastic': Freeze PointWorld + deterministic head (mu fixed!); train stochastic head ONLY with ES + VS.
      - 'e4_joint':         Jointly fine-tune deterministic + stochastic heads (+ optional last PTv3 dec stage).
    """

    def __init__(self, pw_base_model: nn.Module, cfg: ADiFConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.args = pw_base_model.args
        self.device = pw_base_model.device
        self.T = int(pw_base_model.T)         # 11
        self.T_pred = self.T - 1              # 10
        self.D = int(pw_base_model.channels)  # 256 for large-droid+behavior

        unfreeze_ptv3 = (cfg.stage == "e4_joint") and cfg.unfreeze_last_ptv3_dec
        self.backbone = PointWorldBackboneHook(
            pw_base_model,
            freeze_all=True,
            unfreeze_last_ptv3_dec=unfreeze_ptv3,
        )

        # ------------------------------------------------------------------ #
        # 1. Deterministic Center Branch (ODF + TAG-Graph or G1 Baseline)    #
        # ------------------------------------------------------------------ #
        self.factorizer: Optional[nn.Module] = None
        self.interaction_graph: Optional[nn.Module] = None
        self.det_baseline_head: Optional[nn.Module] = None

        need_factor_graph_scaffold = (
            cfg.det_variant in ("odf_no_graph", "odf_prefix", "odf_static_graph", "odf_random_graph", "adif_det")
            or (
                cfg.stoch_variant not in ("none", "heteroscedastic_point")
                and cfg.det_variant == "none"
            )
        )

        if need_factor_graph_scaffold:
            graph_mode_map = {
                "adif_det": "tag_graph",
                "odf_static_graph": "static_graph",
                "odf_random_graph": "random_graph",
                "odf_no_graph": "no_graph",
                "odf_prefix": "no_graph",
                "none": "tag_graph",
            }
            self.factorizer = ActionAwareOverlappingFactorizer(
                in_dim=self.D,
                factor_dim=cfg.factor_dim,
                hidden_dim=cfg.hidden_dim,
                K=cfg.num_factors,
                top_m=cfg.assign_top_m,
                T_pred=self.T_pred,
                assign_mode=cfg.assign_mode,
                fps_motion_boost=cfg.fps_motion_boost,
                use_bg_retention_gate=cfg.use_bg_retention_gate,
            )
            self.interaction_graph = TrajectorySweptInteractionGraph(
                pw_dim=self.D,
                factor_dim=cfg.factor_dim,
                hidden_dim=cfg.hidden_dim,
                num_edges=cfg.num_edges,
                max_degree=cfg.max_node_degree,
                T_pred=self.T_pred,
                graph_mode=graph_mode_map[cfg.det_variant],
            )
        elif cfg.det_variant == "residual_mlp":
            self.det_baseline_head = PointwiseResidualMLPHead(pw_dim=self.D, T_pred=self.T_pred)
        elif cfg.det_variant == "se3_grouping":
            self.det_baseline_head = SE3RigidGroupingHead(
                pw_dim=self.D, K=cfg.num_factors, T_pred=self.T_pred
            )
        elif cfg.det_variant == "slot_static":
            self.det_baseline_head = SlotStaticFactorHead(
                pw_dim=self.D, K=cfg.num_factors, T_pred=self.T_pred
            )

        # ------------------------------------------------------------------ #
        # 2. Stochastic Coupling Branch (CE-ASC or Equal-256D G2 Baseline)   #
        # ------------------------------------------------------------------ #
        self.stoch_head: Optional[CovarianceExplicitStochasticHead] = None
        if cfg.stoch_variant != "none":
            self.stoch_head = CovarianceExplicitStochasticHead(
                mode=cfg.stoch_variant,
                pw_dim=self.D,
                factor_dim=cfg.factor_dim,
                K=cfg.num_factors,
                num_edges=cfg.num_edges,
                edge_z_dim=cfg.edge_z_dim,
                total_z_budget=cfg.total_z_budget,
                T_pred=self.T_pred,
                init_std_m=cfg.init_stoch_std_m,
            )

        # Load pretrained deterministic head if running E2/E3 on top of a trained E1 center
        if cfg.det_head_ckpt is not None:
            self.load_adif_weights(cfg.det_head_ckpt, strict_stoch=False)
        if cfg.adif_ckpt is not None:
            self.load_adif_weights(cfg.adif_ckpt, strict_stoch=True)

        self.apply_stage_freeze_policy()

    @property
    def pw(self) -> nn.Module:
        return self.backbone.pw

    def normalize(self, og: torch.Tensor) -> torch.Tensor:
        return self.pw.normalize(og)

    def unnormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        return self.pw.unnormalize(normalized)

    def apply_stage_freeze_policy(self) -> None:
        stage = self.cfg.stage
        det_modules = [m for m in (self.factorizer, self.interaction_graph, self.det_baseline_head) if m is not None]

        if stage == "e0_frozen_pw":
            for p in self.parameters():
                p.requires_grad_(False)

        elif stage == "e1_deterministic":
            self.backbone.set_backbone_trainable(unfreeze_last_ptv3_dec=self.cfg.unfreeze_last_ptv3_dec)
            for m in det_modules:
                for p in m.parameters():
                    p.requires_grad_(True)
            if self.stoch_head is not None:
                for p in self.stoch_head.parameters():
                    p.requires_grad_(False)

        elif stage == "e2_e3_stochastic":
            # CRITICAL ATTRIBUTION RULE: Freeze both PointWorld AND deterministic branch so mu_flow_m
            # is 100% identical across CE-ASC, Node-Stochastic, Global-Latent, and Low-Rank!
            self.backbone.set_backbone_trainable(unfreeze_last_ptv3_dec=False)
            for m in det_modules:
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
            assert self.stoch_head is not None, "e2_e3_stochastic requires a valid stoch_head."
            for p in self.stoch_head.parameters():
                p.requires_grad_(True)

        elif stage == "e4_joint":
            self.backbone.set_backbone_trainable(unfreeze_last_ptv3_dec=self.cfg.unfreeze_last_ptv3_dec)
            for m in det_modules:
                for p in m.parameters():
                    p.requires_grad_(True)
            if self.stoch_head is not None:
                for p in self.stoch_head.parameters():
                    p.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.train(mode)
        if self.cfg.stage == "e2_e3_stochastic":
            for m in (self.factorizer, self.interaction_graph, self.det_baseline_head):
                if m is not None:
                    m.eval()
        return self

    def trainable_parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        det_cnt = sum(
            p.numel()
            for m in (self.factorizer, self.interaction_graph, self.det_baseline_head)
            if m is not None
            for p in m.parameters()
        )
        stoch_cnt = sum(p.numel() for p in self.stoch_head.parameters()) if self.stoch_head is not None else 0
        return {
            "total_params": total,
            "trainable_params": trainable,
            "det_head_params": det_cnt,
            "stoch_head_params": stoch_cnt,
        }

    def export_adif_state_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"adif_config": self.cfg.to_dict()}
        if self.factorizer is not None:
            payload["factorizer"] = self.factorizer.state_dict()
        if self.interaction_graph is not None:
            payload["interaction_graph"] = self.interaction_graph.state_dict()
        if self.det_baseline_head is not None:
            payload["det_baseline_head"] = self.det_baseline_head.state_dict()
        if self.stoch_head is not None:
            payload["stoch_head"] = self.stoch_head.state_dict()
        if self.cfg.unfreeze_last_ptv3_dec:
            dp = self.pw.dynamics_predictor
            payload["ptv3_last_dec"] = dp.predictor_model.dec[-1].state_dict()
            payload["pw_film_params"] = {
                k: getattr(dp, k).detach().cpu()
                for k in ("skip_film_gamma", "skip_film_beta", "robot_film_gamma", "robot_film_beta")
                if hasattr(dp, k)
            }
        return payload

    def load_adif_weights(self, ckpt_path: str, strict_stoch: bool = True) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"ADiF checkpoint not found: {ckpt_path}")
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if self.factorizer is not None and "factorizer" in blob:
            self.factorizer.load_state_dict(blob["factorizer"], strict=True)
        if self.interaction_graph is not None and "interaction_graph" in blob:
            self.interaction_graph.load_state_dict(blob["interaction_graph"], strict=True)
        if self.det_baseline_head is not None and "det_baseline_head" in blob:
            self.det_baseline_head.load_state_dict(blob["det_baseline_head"], strict=True)
        if self.stoch_head is not None and "stoch_head" in blob:
            self.stoch_head.load_state_dict(blob["stoch_head"], strict=strict_stoch)
        if self.cfg.unfreeze_last_ptv3_dec and "ptv3_last_dec" in blob:
            dp = self.pw.dynamics_predictor
            dp.predictor_model.dec[-1].load_state_dict(blob["ptv3_last_dec"], strict=True)
            for k, v in blob.get("pw_film_params", {}).items():
                if hasattr(dp, k):
                    getattr(dp, k).data.copy_(v.to(getattr(dp, k).device))

    def forward(
        self,
        data_dict: Dict[str, Any],
        training: bool = True,
        encoded_scene_feat0: Optional[torch.Tensor] = None,
        num_samples_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        prefix_model = self.cfg.det_variant == "odf_prefix"
        if prefix_model and encoded_scene_feat0 is not None:
            raise ValueError("odf_prefix encodes the neutral robot plan internally")
        reference = hold_after(data_dict, 0) if prefix_model else data_dict
        ctx = self.backbone.forward_backbone(reference, encoded_scene_feat0=encoded_scene_feat0)
        dom_idx = ctx["dom_idx"]
        scene_coord0 = ctx["scene_coord0"]
        scene_exists0 = ctx["scene_exists0"]
        robot_coord_seq = ctx["robot_coord_seq"]
        robot_exists = ctx["robot_exists"]
        padded_scene_feat = ctx["padded_scene_feat"]
        padded_robot_feat = ctx["padded_robot_feat"]
        base_flow_norm = ctx["base_flow_norm"]
        base_flow_m = ctx["base_flow_m"]
        out_log_var = ctx["base_log_var"]

        B_raw = None
        B_tilde = None
        graph_out = None

        # ------------------------------------------------------------------ #
        # Deterministic Branch                                               #
        # ------------------------------------------------------------------ #
        det_grad_enabled = (self.cfg.stage in ("e1_deterministic", "e4_joint")) and training
        det_ctx = torch.enable_grad() if det_grad_enabled else torch.no_grad()

        with det_ctx:
            if self.cfg.stage == "e0_frozen_pw" or (
                self.cfg.det_variant == "none" and self.factorizer is None and self.det_baseline_head is None
            ):
                delta_flow_m = torch.zeros_like(base_flow_m)
                mu_flow_m = base_flow_m

            elif self.factorizer is not None and self.interaction_graph is not None:
                odf_out = self.factorizer(
                    scene_coord0,
                    scene_exists0,
                    padded_scene_feat,
                    base_flow_m,
                    robot_coord_seq=robot_coord_seq,
                    robot_exists=robot_exists,
                )
                if prefix_model:
                    # The scene representation and factor support come from the initial hold.
                    # Inject each real robot token into the recurrent update at its own time.
                    actual = self.pw.normalize_robot_features(robot_features_to_date(data_dict))
                    held = self.pw.normalize_robot_features(reference["robot_features"])
                    with torch.autocast(device_type=actual.device.type, enabled=False):
                        raw_change = self.pw.robot_proj(actual.float()) - self.pw.robot_proj(held.float())
                    padded_robot_feat = padded_robot_feat + raw_change
                    robot_coord_seq = data_dict["robot_flows"]
                    robot_exists = data_dict["robot_exists"].reshape(robot_coord_seq.shape[:-1]).bool()
                graph_out = self.interaction_graph(
                    odf_out,
                    scene_coord0,
                    base_flow_m,
                    robot_coord_seq,
                    robot_exists,
                    padded_robot_feat,
                )
                B_raw = odf_out["B_raw"]
                B_tilde = odf_out["B_tilde"]
                if self.cfg.det_variant == "none":
                    # Used when testing stochastic heads directly around raw PointWorld center mu_PW
                    delta_flow_m = torch.zeros_like(base_flow_m)
                    mu_flow_m = base_flow_m
                    graph_out = dict(graph_out)
                    graph_out["mu_flow_m"] = mu_flow_m
                else:
                    delta_flow_m = graph_out["delta_flow_m"]
                    mu_flow_m = graph_out["mu_flow_m"]

            elif self.cfg.det_variant == "residual_mlp":
                det_res = self.det_baseline_head(
                    scene_coord0, scene_exists0, padded_scene_feat, base_flow_m, robot_coord_seq, robot_exists
                )
                delta_flow_m = det_res["delta_flow_m"]
                mu_flow_m = det_res["mu_flow_m"]

            else:  # se3_grouping or slot_static
                det_res = self.det_baseline_head(scene_coord0, scene_exists0, padded_scene_feat, base_flow_m)
                delta_flow_m = det_res["delta_flow_m"]
                mu_flow_m = det_res["mu_flow_m"]
                B_raw = det_res.get("B_raw")
                B_tilde = det_res.get("B_tilde")

        # Exact linear residual scaling in normalized coordinates (0.0 drift when delta_flow_m == 0)
        mu_flow_norm = base_flow_norm + self.backbone.delta_meters_to_norm(delta_flow_m, dom_idx)
        mu_scene_flows = scene_coord0.unsqueeze(1) + mu_flow_m

        # ------------------------------------------------------------------ #
        # Stochastic Branch                                                  #
        # ------------------------------------------------------------------ #
        samples_flow_m = None
        r_factors = None
        if self.stoch_head is not None and self.cfg.stage in ("e2_e3_stochastic", "e4_joint"):
            S = (
                int(num_samples_override)
                if num_samples_override is not None
                else (self.cfg.num_train_samples if training else self.cfg.num_eval_samples)
            )
            stoch_out = self.stoch_head(
                mu_flow_m=mu_flow_m,
                scene_coord0=scene_coord0,
                scene_exists0=scene_exists0,
                padded_scene_feat=padded_scene_feat,
                B_tilde=B_tilde,
                graph_out=graph_out,
                num_samples=S,
            )
            samples_flow_m = stoch_out["samples_flow_m"]   # (B, S, T, Ns, 3) meters
            r_factors = stoch_out["r_factors"]
            out_log_var = stoch_out["pred_log_var"]        # (B, T, Ns, 1)

        # Build output dictionary 100% compatible with NVlabs/PointWorld BaseModel & Tester!
        var = torch.exp(out_log_var.clamp(min=-13.8155, max=4.6052)).squeeze(-1)
        conf = (1.0 - (var - 1e-6) / (1e2 - 1e-6)).clamp(0.0, 1.0)

        outputs: Dict[str, Any] = {
            "pred": mu_flow_norm,
            "scene_relative_norm": mu_flow_norm,
            "scene_relative": mu_flow_m,
            "scene_flows": mu_scene_flows,
            "log_var": out_log_var,
            "confidence": conf,
            "_has_nan_outputs": bool(not torch.isfinite(mu_scene_flows).all()),
            # ADiF-specific diagnostic & probabilistic payloads
            "base_flow_m": base_flow_m,
            "delta_flow_m": delta_flow_m,
            "B_raw": B_raw,
            "B_tilde": B_tilde,
            "edge_index": graph_out["edge_index"] if graph_out is not None else None,
            "gates_seq": graph_out["gates_seq"] if graph_out is not None else None,
            "samples_flow_m": samples_flow_m,
            "r_factors": r_factors,
        }
        return outputs

    def loss_fn(self, outputs: Dict[str, Any], data_dict: Dict[str, Any], training: bool = True):
        """
        Computes official PointWorld loss & all official per-domain L2 metrics, then seamlessly
        augments with ODF/TAG-Graph structural regularizers (E1/E4) and Proper Scoring Losses (E2/E3/E4).
        """
        pw_det_loss, log_dict = self.pw.loss_fn(outputs, data_dict, training=training)

        context = data_dict["scene_context_mask"].squeeze(-1).bool()
        exists = data_dict["scene_exists"].squeeze(-1).bool()
        supervised = data_dict["scene_supervised_mask"].squeeze(-1).bool()
        pred_exists_supervised = (~context) & exists & supervised
        scene_exists0 = exists[:, 0]

        reg_dict = compute_factor_and_graph_regularizers(
            B_raw=outputs.get("B_raw"),
            gates_seq=outputs.get("gates_seq"),
            scene_exists0=scene_exists0,
            point_motion_weights=data_dict.get("point_weights") if training else None,
            lambda_sparse=self.cfg.lambda_sparse,
            lambda_cover=self.cfg.lambda_cover,
            lambda_edge=self.cfg.lambda_edge,
            lambda_anticollapse=self.cfg.lambda_anticollapse,
        )
        for k, v in reg_dict.items():
            if k != "reg_loss":
                log_dict[k] = float(v.item())

        prob_loss = torch.zeros_like(pw_det_loss)
        samples_flow_m = outputs.get("samples_flow_m")
        if samples_flow_m is not None:
            gt_flow_m = data_dict["gt_scene_flows_relative"].to(samples_flow_m.device)
            prob_dict = compute_probabilistic_losses(
                samples_flow_m=samples_flow_m,
                gt_flow_m=gt_flow_m,
                base_flow_m=outputs["base_flow_m"],
                scene_coord0=data_dict["scene_flows"][:, 0].to(samples_flow_m.device),
                pred_exists_supervised=pred_exists_supervised.to(samples_flow_m.device),
                w_min=self.cfg.es_w_min,
                tau_meters=self.cfg.es_tau_meters,
                p_order=self.cfg.vs_p_order,
                num_pairs=self.cfg.vs_num_pairs,
                lambda_es=self.cfg.lambda_es,
                lambda_vs=self.cfg.lambda_vs,
            )
            prob_loss = prob_dict["prob_loss"]
            for k, v in prob_dict.items():
                if k != "prob_loss":
                    log_dict[k] = float(v.item())

            # Also track sample-mean Moving-point L2 during evaluation to prove E[Y] == mu empirically!
            if not training:
                with torch.no_grad():
                    moved = data_dict["scene_moved_mask"].squeeze(-1).bool().to(samples_flow_m.device)
                    mean_pred_flows = data_dict["scene_flows"][:, :1].to(samples_flow_m.device) + samples_flow_m.mean(dim=1)
                    l2_ens = torch.norm(mean_pred_flows - data_dict["gt_scene_flows"].to(samples_flow_m.device), dim=-1)
                    m_mask = moved & pred_exists_supervised.to(samples_flow_m.device)
                    if m_mask.any():
                        log_dict["prob/sample_mean_l2_moved"] = float(l2_ens[m_mask].mean().item())

        # Pure Sobolev H^1 Trajectory Loss in metric space: L2 position + first-order velocity consistency
        gt_flow_m = data_dict["gt_scene_flows_relative"].to(outputs["scene_relative"].device).float()
        mu_flow_m = outputs["scene_relative"].float()
        moved_mask = data_dict["scene_moved_mask"].squeeze(-1).bool().to(mu_flow_m.device)
        static_mask = data_dict["scene_static_mask"].squeeze(-1).bool().to(mu_flow_m.device)
        sup_fut = pred_exists_supervised[:, 1:].to(mu_flow_m.device)

        err_pos = mu_flow_m[:, 1:] - gt_flow_m[:, 1:]
        pos_l2 = torch.sqrt((err_pos ** 2).sum(dim=-1) + 1e-8)

        vel_pred = mu_flow_m[:, 1:] - mu_flow_m[:, :-1]
        vel_gt = gt_flow_m[:, 1:] - gt_flow_m[:, :-1]
        vel_l2 = torch.sqrt(((vel_pred - vel_gt) ** 2).sum(dim=-1) + 1e-8)

        mov_fut = sup_fut & moved_mask[:, 1:]
        sta_fut = sup_fut & static_mask[:, 1:]
        mov_pos_loss = (pos_l2 * mov_fut.float()).sum() / mov_fut.float().sum().clamp(min=1.0)
        mov_vel_loss = (vel_l2 * mov_fut.float()).sum() / mov_fut.float().sum().clamp(min=1.0)
        sta_pos_loss = (pos_l2 * sta_fut.float()).sum() / sta_fut.float().sum().clamp(min=1.0)

        adif_det_loss = 100.0 * (mov_pos_loss + 0.5 * mov_vel_loss + 0.5 * sta_pos_loss)
        log_dict["adif/sobolev_h1_loss"] = float(adif_det_loss.detach().item())

        # Stage-specific total optimization objective
        if self.cfg.stage == "e0_frozen_pw":
            total_loss = pw_det_loss
        elif self.cfg.stage == "e1_deterministic":
            total_loss = adif_det_loss + reg_dict["reg_loss"]
        elif self.cfg.stage == "e2_e3_stochastic":
            # Only optimize stochastic head via proper scoring rules; center mu is strictly frozen!
            total_loss = prob_loss
        else:  # e4_joint
            total_loss = adif_det_loss + reg_dict["reg_loss"] + self.cfg.lambda_prob_in_e4 * prob_loss

        log_dict["adif/total_loss"] = float(total_loss.detach().item())
        return total_loss, log_dict
