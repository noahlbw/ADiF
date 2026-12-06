#!/usr/bin/env python3
"""
ADiF Full Evaluation + Counterfactual Region-Shuffling + Paired Episode Bootstrap Suite.

Evaluates:
  1. All official PointWorld metrics (`l2_moved/mean`, `l2_static/mean`, `filtered_l2_moved/mean`),
  2. Structural & Multi-hop Contact metrics (`contact_direct_moved_l2`, `secondary_indirect_moved_l2`),
  3. Proper Multivariate Probabilistic Scores (`prob/es_weighted`, `prob/es_unweighted`, `prob/vs_sparse`),
  4. Knock-Out Cross-Region Sample Pairing Shuffling Counterfactual (`vs_intact` vs `vs_shuffled`, `pairing_gain`),
  5. Exports per-episode score JSON so `paired_episode_bootstrap_ci` produces 95% CIs across methods!
"""

from collections import defaultdict
import json
import math
import os
import sys
import time
import numpy as np
import torch
from tqdm import tqdm

from adif.pw_cli_bridge import parse_pw_and_adif_args
from adif.models.adif_world_model import ADiFWorldModel
from adif.evaluation.structural_metrics import compute_contact_and_proximity_l2
from adif.evaluation.shuffle_counterfactual import evaluate_clip_cross_region_suite


@torch.no_grad()
def run_adif_evaluation() -> dict:
    pw_args, adif_cfg = parse_pw_and_adif_args()
    os.environ["WANDB_MODE"] = "disabled"
    torch.set_float32_matmul_precision("high")

    from evaluation.tester import Tester

    tester = Tester(pw_args)
    raw_pw = tester.model.module if hasattr(tester.model, "module") else tester.model
    adif_model = ADiFWorldModel(raw_pw, adif_cfg).to(tester.device)
    adif_model.eval()

    dataloader, _ = tester._build_eval_loader("test", enable_mask=False)
    max_batches = getattr(pw_args, "eval_num_batches", -1)
    if max_batches is None or int(max_batches) < 0:
        max_batches = float("inf")
    else:
        max_batches = int(max_batches)

    scalar_sums = defaultdict(float)
    scalar_counts = defaultdict(int)
    episode_scores = defaultdict(lambda: defaultdict(list))
    latencies_ms = []

    iterator = tqdm(dataloader, desc=f"Eval ADiF [{adif_cfg.det_variant}+{adif_cfg.stoch_variant}]")
    for b_idx, batch in enumerate(iterator):
        if b_idx >= max_batches:
            break

        batch_gpu = {
            k: v.to(tester.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        B = batch_gpu["scene_flows"].shape[0]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        with torch.autocast(device_type="cuda", dtype=tester.amp_dtype, enabled=torch.cuda.is_available()):
            outputs = adif_model(batch_gpu, training=False, num_samples_override=adif_cfg.num_eval_samples)
            _, loss_dict = adif_model.loss_fn(outputs, batch_gpu, training=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0 / max(1, B))

        # Contact & Multi-hop Secondary Moving L2
        context = batch_gpu["scene_context_mask"].squeeze(-1).bool()
        exists = batch_gpu["scene_exists"].squeeze(-1).bool()
        supervised = batch_gpu["scene_supervised_mask"].squeeze(-1).bool()
        moved = batch_gpu["scene_moved_mask"].squeeze(-1).bool()
        pred_sup = (~context) & exists & supervised

        contact_stats = compute_contact_and_proximity_l2(
            pred_flows=outputs["scene_flows"],
            gt_flows=batch_gpu["gt_scene_flows"],
            robot_flows=batch_gpu["robot_flows"],
            robot_exists=batch_gpu["robot_exists"].bool(),
            pred_exists_supervised=pred_sup,
            moved_mask=moved,
        )
        loss_dict.update(contact_stats)

        # Cross-Region Variogram & Sample-Pairing Shuffle Counterfactual
        samples_flow_m = outputs.get("samples_flow_m")
        if samples_flow_m is not None:
            clip_keys = batch.get("__key__", [f"batch{b_idx}_item{i}" for i in range(B)])
            for i in range(B):
                shuf_res = evaluate_clip_cross_region_suite(
                    samples_flow_m=samples_flow_m[i],
                    gt_flow_m=batch_gpu["gt_scene_flows_relative"][i],
                    scene_coord0=batch_gpu["scene_flows"][i, 0],
                    base_flow_m=outputs["base_flow_m"][i],
                    valid_mask=pred_sup[i],
                )
                ep_id = str(clip_keys[i]).rsplit("-", 1)[0]
                for mk, mv in shuf_res.items():
                    if math.isfinite(mv):
                        scalar_sums[mk] += mv
                        scalar_counts[mk] += 1
                        episode_scores[mk][ep_id].append(mv)

        # Record standard metrics + per-episode L2 for bootstrap CI
        clip_keys = batch.get("__key__", [f"batch{b_idx}_item{i}" for i in range(B)])
        l2_per_pt = torch.norm(outputs["scene_flows"] - batch_gpu["gt_scene_flows"], dim=-1)
        for i in range(B):
            ep_id = str(clip_keys[i]).rsplit("-", 1)[0]
            m_i = pred_sup[i] & moved[i]
            if m_i.any():
                episode_scores["l2_moved"][ep_id].append(float(l2_per_pt[i][m_i].mean().item()))

        for k, v in loss_dict.items():
            val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
            if math.isfinite(val):
                scalar_sums[k] += val * B
                scalar_counts[k] += B

    summary = {k: scalar_sums[k] / scalar_counts[k] for k in sorted(scalar_sums.keys()) if scalar_counts[k] > 0}
    summary["system/latency_ms_per_clip"] = float(np.mean(latencies_ms)) if latencies_ms else float("nan")
    if torch.cuda.is_available():
        summary["system/max_memory_allocated_gb"] = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    out_dir = os.path.join(pw_args.log_dir, pw_args.exp_name or "adif_eval")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "adif_eval_summary.json")
    ep_path = os.path.join(out_dir, "adif_episode_scores.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"adif_config": adif_cfg.to_dict(), "metrics": summary}, f, indent=2)
    with open(ep_path, "w", encoding="utf-8") as f:
        json.dump({mk: dict(eps) for mk, eps in episode_scores.items()}, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"[ADiF Eval] Saved summary -> {summary_path} and episode scores -> {ep_path}")
    return summary


if __name__ == "__main__":
    run_adif_evaluation()
