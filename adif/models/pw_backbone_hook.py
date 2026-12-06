"""
Non-invasive wrapper around NVlabs/PointWorld BaseModel (pointworld/base.py).
Extracts intermediate scene & robot features (padded_scene_feat, padded_robot_feat)
and metric-space base predictions without altering PointWorld's state_dict keys.
"""

from contextlib import nullcontext
from typing import Any, Dict
import torch
import torch.nn as nn


class PointWorldBackboneHook(nn.Module):
    """
    Exposes the internal representation of PointWorld's BaseModel + DynamicsPredictor:
      - padded_scene_feat: (B, Ns, D)   fused DINOv3 + PTv3 + skip FiLM + global robot FiLM
      - padded_robot_feat: (B, T, Nr, D) per-timestep, per-robot-point PTv3 features
      - base_flow_norm:    (B, T, Ns, 3) normalized displacement predicted by official dynamics_head
      - base_flow_m:       (B, T, Ns, 3) unnormalized displacement in meters
      - step_sigmas:       (B, T, 3)     per-domain, per-timestep std for exact residual scaling
    """

    def __init__(
        self,
        pw_base_model: nn.Module,
        freeze_all: bool = True,
        unfreeze_last_ptv3_dec: bool = False,
    ):
        super().__init__()
        self.pw = pw_base_model
        self.T = int(self.pw.T)                # 11 (1 context + 10 predicted steps)
        self.D = int(self.pw.channels)         # 256 for large-droid+behavior, 128 for small-droid
        self.unfreeze_last_ptv3_dec = bool(unfreeze_last_ptv3_dec)

        if freeze_all:
            self.set_backbone_trainable(unfreeze_last_ptv3_dec=self.unfreeze_last_ptv3_dec)

    def set_backbone_trainable(self, unfreeze_last_ptv3_dec: bool = False) -> None:
        self.unfreeze_last_ptv3_dec = bool(unfreeze_last_ptv3_dec)
        for p in self.pw.parameters():
            p.requires_grad_(False)
        self.pw.eval()

        if self.unfreeze_last_ptv3_dec:
            # E4 optional partial fine-tuning: unfreeze ONLY the final PTv3 decoder stage + FiLM
            dp = self.pw.dynamics_predictor
            ptv3 = dp.predictor_model
            if hasattr(ptv3, "dec") and len(ptv3.dec) > 0:
                # Unfreeze ONLY the post-CPE Attention+MLP of the final PTv3 decoder block (~0.79M params!)
                # Keeps all upstream blocks & SubMConv3d (cpe) frozen -> ZERO spconv backward on H200!
                last_stage = ptv3.dec[-1]
                last_block = last_stage[-1] if hasattr(last_stage, "__getitem__") else last_stage
                unfrozen_any = False
                for attr in ("norm1", "attn", "ls1", "norm2", "mlp", "ls2"):
                    if hasattr(last_block, attr):
                        for p in getattr(last_block, attr).parameters():
                            p.requires_grad_(True)
                        unfrozen_any = True
                if not unfrozen_any:
                    for p in last_stage.parameters():
                        p.requires_grad_(True)
            for param_name in ("skip_film_gamma", "skip_film_beta", "robot_film_gamma", "robot_film_beta"):
                if hasattr(dp, param_name):
                    getattr(dp, param_name).requires_grad_(True)
            # Keep DINOv3 strictly frozen regardless!
            if hasattr(self.pw, "scene_feature_encoder") and hasattr(self.pw.scene_feature_encoder, "_freeze_encoder"):
                self.pw.scene_feature_encoder._freeze_encoder()

    def train(self, mode: bool = True):
        super().train(mode)
        # Crucial subtlety: PointWorld sets PTV3_DROP_PATH = 0.3!
        # When frozen in E1/E2/E3, we MUST keep self.pw in eval() mode so DropPath is disabled
        # and the frozen center trajectory is 100% deterministic and matches official eval.py!
        if not self.unfreeze_last_ptv3_dec:
            self.pw.eval()
        else:
            # Keep all frozen PTv3 stages in eval() (avoid DropPath=0.3 noise in frozen blocks!)
            self.pw.eval()
            dp = self.pw.dynamics_predictor
            ptv3 = dp.predictor_model
            if hasattr(ptv3, "dec") and len(ptv3.dec) > 0:
                ptv3.dec[-1].train(mode)
        return self

    def delta_meters_to_norm(self, delta_m: torch.Tensor, dom_idx: torch.Tensor) -> torch.Tensor:
        """
        Exact linear scaling of a metric displacement residual into normalized space:
        normalize(base_m + delta_m) - normalize(base_m) == delta_m / sigmas
        Guarantees 0.0 bit-exact identity when delta_m == 0!
        """
        sigmas = self.pw.norm_stats_per_step_var[dom_idx].sqrt()  # (B, T, 3)
        return delta_m / sigmas.unsqueeze(2)

    def forward_backbone(self, data_dict: Dict[str, Any], encoded_scene_feat0: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        grad_ctx = torch.enable_grad() if self.unfreeze_last_ptv3_dec and self.training else torch.no_grad()
        pw = self.pw

        with grad_ctx:
            scene_coord0 = data_dict["scene_flows"][:, 0]       # (B, Ns, 3)
            scene_exists0 = data_dict["scene_exists"][:, 0]     # (B, Ns) bool
            if scene_exists0.ndim == 3 and scene_exists0.shape[-1] == 1:
                scene_exists0 = scene_exists0.squeeze(-1)
            scene_exists0 = scene_exists0.bool()

            robot_coord_seq = data_dict["robot_flows"]          # (B, T, Nr, 3)
            robot_feat_seq = data_dict["robot_features"]        # (B, T, Nr, Fr)
            robot_exists = data_dict["robot_exists"]            # (B, T, Nr) bool
            if robot_exists.ndim == 4 and robot_exists.shape[-1] == 1:
                robot_exists = robot_exists.squeeze(-1)
            robot_exists = robot_exists.bool()

            B, Ns, _ = scene_coord0.shape
            _, T, Nr, _ = robot_coord_seq.shape
            device = scene_coord0.device

            batch_domains = data_dict["__domain__"]
            dom_idx = torch.tensor(
                [pw._domain_to_index[dom] for dom in batch_domains],
                device=device,
                dtype=torch.long,
            )
            pw._current_domain_indices = dom_idx

            # Allow shortcut injection for fast synthetic unit tests without DINOv3 weights
            if encoded_scene_feat0 is not None:
                scene_feat0 = encoded_scene_feat0
            elif "_precomputed_encoded_scene_feat0" in data_dict:
                scene_feat0 = data_dict["_precomputed_encoded_scene_feat0"]
            else:
                with torch.no_grad():
                    scene_feat0 = pw.encode_scene_features(data_dict)  # (B, Ns, D)

            robot_feat_norm = pw.normalize_robot_features(robot_feat_seq)
            autocast_off = torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext()
            with autocast_off:
                robot_raw = pw.robot_proj(robot_feat_norm.float())
                time_emb = pw.time_embed(pw.time_steps.view(1, T)).unsqueeze(2).expand(B, T, Nr, -1)
                robot_feat = robot_raw + time_emb + pw.robot_type_emb.view(1, 1, 1, -1)

            dp = pw.dynamics_predictor
            coord = torch.cat([scene_coord0, robot_coord_seq.reshape(B, T * Nr, 3)], dim=1)
            feat = torch.cat([scene_feat0, robot_feat.reshape(B, T * Nr, self.D)], dim=1)
            exists = torch.cat([scene_exists0, robot_exists.reshape(B, T * Nr)], dim=1)
            is_robot = torch.cat(
                [
                    torch.zeros(B, Ns, 1, dtype=torch.bool, device=device),
                    torch.ones(B, T * Nr, 1, dtype=torch.bool, device=device),
                ],
                dim=1,
            ).flatten()
            batch_vec = torch.arange(B, device=device).repeat_interleave(Ns + T * Nr)

            pt_dict = {
                "coord": coord[exists],
                "feat": feat[exists],
                "batch": batch_vec[exists.flatten()],
                "is_robot": is_robot[exists.flatten()],
                "grid_size": dp._grid_size,
            }
            point = dp.predictor_model(pt_dict)

            with autocast_off:
                pt_feat_fp32 = point.feat.float()
                scene_mask = ~is_robot[exists.flatten()]
                robot_mask = is_robot[exists.flatten()]

                scene_feat_output = pt_feat_fp32.new_zeros(B, Ns, self.D)
                scene_feat_output[scene_exists0] = pt_feat_fp32[scene_mask]
                skip_modulated = scene_feat0.float() * dp.skip_film_gamma.float() + dp.skip_film_beta.float()

                padded_robot_features = pt_feat_fp32.new_zeros(B, T * Nr, self.D)
                padded_robot_features[robot_exists.reshape(B, T * Nr)] = pt_feat_fp32[robot_mask]
                padded_robot_features = padded_robot_features.view(B, T, Nr, self.D)

                robot_global_summaries = []
                for b in range(B):
                    valid_rf = padded_robot_features[b][robot_exists[b]]
                    if valid_rf.shape[0] > 0:
                        batch_summary = valid_rf.max(dim=0, keepdim=True)[0]
                    else:
                        batch_summary = pt_feat_fp32.new_zeros(1, self.D)
                    robot_global_summaries.append(batch_summary)

                robot_global_summary = torch.stack(robot_global_summaries, dim=0).expand(-1, Ns, -1)
                robot_modulated = robot_global_summary * dp.robot_film_gamma.float() + dp.robot_film_beta.float()
                padded_scene_feat = scene_feat_output + skip_modulated + robot_modulated  # (B, Ns, D)

                # Official base displacement prediction (keep grad flowing to dec[-1] when adapting last decoder!)
                head_grad_ctx = torch.enable_grad() if (self.unfreeze_last_ptv3_dec and self.training) else torch.no_grad()
                with head_grad_ctx:
                    dyn_out = dp.dynamics_head(padded_scene_feat).view(B, Ns, T - 1, 3).permute(0, 2, 1, 3)
                    zeros_first = dyn_out.new_zeros(B, 1, Ns, 3)
                    base_flow_norm = torch.cat([zeros_first, dyn_out], dim=1)             # (B, T, Ns, 3)
                    base_flow_m = pw.unnormalize(base_flow_norm)                          # (B, T, Ns, 3) meters

                with torch.no_grad():
                    lv_out = dp.log_var_head(padded_scene_feat).view(B, Ns, T - 1, dp.u_dim).permute(0, 2, 1, 3)
                    base_log_var = torch.cat([lv_out.new_zeros(B, 1, Ns, dp.u_dim), lv_out], dim=1)

        return {
            "dom_idx": dom_idx,                           # (B,)
            "scene_coord0": scene_coord0.float(),         # (B, Ns, 3)
            "scene_exists0": scene_exists0,               # (B, Ns) bool
            "robot_coord_seq": robot_coord_seq.float(),   # (B, T, Nr, 3)
            "robot_exists": robot_exists,                 # (B, T, Nr) bool
            "padded_scene_feat": padded_scene_feat,       # (B, Ns, D) fp32
            "padded_robot_feat": padded_robot_features,   # (B, T, Nr, D) fp32
            "base_flow_norm": base_flow_norm,             # (B, T, Ns, 3) fp32
            "base_flow_m": base_flow_m,                   # (B, T, Ns, 3) fp32 meters
            "base_log_var": base_log_var,                 # (B, T, Ns, 1) fp32
        }
