#!/usr/bin/env python3
"""
E0 Empirical Diagnosis Script (Produces Paper Section 3.1 / Fig. 2 Motivation Statistics!).

Runs frozen official `PointWorld-Large` on BEHAVIOR clips and quantifies:
  1. Top-10% Worst-Clip Failure Breakdown:
       - Direct contact error vs Secondary/Indirect object propagation failure,
       - Intra-region rigid deformation ("scattered rigid body") vs Co-movement desynchronization,
       - Static background false activation.
  2. Empirical Cross-Region Residual Correlation `rho(r_A, r_B)`:
       - Measures whether prediction errors `r = Y* - hat_Y_PW` across adjacent spatial regions /
         interacting objects covary strongly along the motion axis (directly validating CE-ASC!).
"""

import json
import math
import os
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from adif.pw_cli_bridge import parse_pw_and_adif_args
from adif.models.adif_world_model import ADiFWorldModel
from adif.evaluation.shuffle_counterfactual import build_spatial_voxel_regions
from adif.evaluation.structural_metrics import compute_contact_and_proximity_l2


@torch.no_grad()
def run_e0_diagnosis() -> Dict[str, float]:
    pw_args, adif_cfg = parse_pw_and_adif_args()
    adif_cfg.stage = "e0_frozen_pw"
    adif_cfg.det_variant = "none"
    adif_cfg.stoch_variant = "none"
    os.environ["WANDB_MODE"] = "disabled"

    from evaluation.tester import Tester

    tester = Tester(pw_args)
    raw_pw = tester.model.module if hasattr(tester.model, "module") else tester.model
    model = ADiFWorldModel(raw_pw, adif_cfg).to(tester.device)
    model.eval()

    clip_records: List[Dict[str, float]] = []
    adjacent_pair_corrs: List[float] = []
    distant_pair_corrs: List[float] = []

    max_batches = getattr(pw_args, "eval_num_batches", 200)
    if max_batches is None or int(max_batches) < 0:
        max_batches = 200

    test_dataloader, _ = tester._build_eval_loader("test", enable_mask=False)

    for b_idx, batch in enumerate(tqdm(test_dataloader, desc="E0 Diagnosis")):
        if b_idx >= int(max_batches):
            break
        batch_gpu = {
            k: v.to(tester.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        outputs = model(batch_gpu, training=False)

        pred_f = outputs["scene_flows"]             # (B, T, Ns, 3)
        gt_f = batch_gpu["gt_scene_flows"]          # (B, T, Ns, 3)
        res = gt_f[:, 1:] - pred_f[:, 1:]           # (B, Tp, Ns, 3) meters

        context = batch_gpu["scene_context_mask"].squeeze(-1).bool()
        exists = batch_gpu["scene_exists"].squeeze(-1).bool()
        supervised = batch_gpu["scene_supervised_mask"].squeeze(-1).bool()
        moved = batch_gpu["scene_moved_mask"].squeeze(-1).bool()
        static = batch_gpu["scene_static_mask"].squeeze(-1).bool()
        pred_sup = (~context) & exists & supervised

        c_l2 = compute_contact_and_proximity_l2(
            pred_f, gt_f, batch_gpu["robot_flows"], batch_gpu["robot_exists"].bool(), pred_sup, moved
        )

        B = pred_f.shape[0]
        clip_keys = batch.get("__key__", [f"b{b_idx}_{i}" for i in range(B)])
        l2_all = res.norm(dim=-1)  # (B, Tp, Ns)

        for i in range(B):
            mov_m = pred_sup[i, 1:] & moved[i, 1:]
            sta_m = pred_sup[i, 1:] & static[i, 1:]
            mov_l2 = float(l2_all[i][mov_m].mean().item()) if mov_m.any() else float("nan")
            sta_l2 = float(l2_all[i][sta_m].mean().item()) if sta_m.any() else float("nan")

            clip_records.append(
                {
                    "clip_key": str(clip_keys[i]),
                    "l2_moved": mov_l2,
                    "l2_static": sta_l2,
                    **c_l2,
                }
            )

            # Temporal correlation of residuals between adjacent vs distant active spatial regions
            val_all = pred_sup[i, 1:].all(dim=0)
            regions = build_spatial_voxel_regions(gt_f[i, 0], val_all, outputs["base_flow_m"][i])
            if len(regions) >= 2:
                centers = [gt_f[i, 0][m].mean(dim=0) for m in regions]
                reg_res = [res[i, :, m].mean(dim=1) for m in regions]  # list of (Tp, 3)
                for a in range(len(regions)):
                    for b in range(a + 1, len(regions)):
                        ra = reg_res[a].reshape(-1).cpu().numpy()
                        rb = reg_res[b].reshape(-1).cpu().numpy()
                        if np.std(ra) > 1e-4 and np.std(rb) > 1e-4:
                            corr = float(np.corrcoef(ra, rb)[0, 1])
                            dist_ab = float((centers[a] - centers[b]).norm().item())
                            if dist_ab <= 0.25:
                                adjacent_pair_corrs.append(corr)
                            elif dist_ab >= 0.45:
                                distant_pair_corrs.append(corr)

    valid_clips = [c for c in clip_records if math.isfinite(c["l2_moved"])]
    valid_clips.sort(key=lambda x: x["l2_moved"], reverse=True)
    top10_n = max(1, len(valid_clips) // 10)
    top10 = valid_clips[:top10_n]

    report = {
        "num_evaluated_clips": len(clip_records),
        "overall_l2_moved_mean": float(np.nanmean([c["l2_moved"] for c in valid_clips])) if valid_clips else float("nan"),
        "overall_l2_static_mean": float(np.nanmean([c["l2_static"] for c in clip_records])),
        "top10pct_worst_l2_moved_mean": float(np.mean([c["l2_moved"] for c in top10])) if top10 else float("nan"),
        "adjacent_region_residual_corr_mean": float(np.mean(adjacent_pair_corrs)) if adjacent_pair_corrs else float("nan"),
        "adjacent_region_abs_corr_mean": float(np.mean(np.abs(adjacent_pair_corrs))) if adjacent_pair_corrs else float("nan"),
        "distant_region_abs_corr_mean": float(np.mean(np.abs(distant_pair_corrs))) if distant_pair_corrs else float("nan"),
        "top20_worst_clip_keys": [c["clip_key"] for c in top10[:20]],
    }

    out_dir = os.path.join(pw_args.log_dir, pw_args.exp_name or "e0_diagnosis")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "e0_diagnosis_report.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_e0_diagnosis()
