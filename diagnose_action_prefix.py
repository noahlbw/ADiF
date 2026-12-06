"""Paired BEHAVIOR prefix interventions. A held action has factual labels only up to the cut."""
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path

import torch

from adif.models.action_prefix import hold_after, prefix_diagonal
from adif.models.adif_world_model import ADiFWorldModel
from adif.pw_cli_bridge import parse_pw_and_adif_args


def masked_stat(errors, mask):
    # Export sums in metres and counts so aggregation is independent of batch size.
    selected = errors[mask]
    if not torch.isfinite(selected).all():
        raise FloatingPointError("Non-finite prediction on a scored point")
    return [selected.double().sum().item(), selected.numel()]


def scored_rows(batch, factual, replay, changed, cut, model_name):
    gt = batch["gt_scene_flows"]
    mask = lambda k: batch[k].reshape(gt.shape[:-1]).bool()
    valid = mask("scene_exists") & mask("scene_supervised_mask") & ~mask("scene_context_mask")
    error = torch.linalg.vector_norm(factual - gt, dim=-1)
    drift = torch.linalg.vector_norm(changed - factual, dim=-1)
    floor = torch.linalg.vector_norm(replay - factual, dim=-1)
    held_error = torch.linalg.vector_norm(changed - gt, dim=-1)
    prefix, suffix = slice(1, cut + 1), slice(cut + 1, None)
    for i, key in enumerate(batch["__key__"]):
        stats = {}
        for group, mask_name in (("moving", "scene_moved_mask"), ("static", "scene_static_mask")):
            m = (valid & mask(mask_name))[i]
            for name, values, time in (("prefix_drift", drift, prefix), ("repeat_drift", floor, prefix),
                                       ("suffix_response", drift, suffix), ("factual_prefix_epe", error, prefix),
                                       ("hold_prefix_epe", held_error, prefix), ("factual_epe", error, slice(1, None))):
                stats[f"{group}/{name}"] = masked_stat(values[i, time], m[time])
        yield {"key": str(key), "cut": cut, "model": model_name, "stats": stats}


def main():
    args, cfg = parse_pw_and_adif_args()
    if cfg.det_variant != "odf_no_graph" or cfg.stoch_variant != "none" or not cfg.adif_ckpt:
        raise ValueError("Use the trained deterministic odf_no_graph checkpoint for both branches")
    if args.eval_num_batches <= 0:
        raise ValueError("Specify a finite positive training-split pilot budget")
    from evaluation.tester import Tester
    tester = Tester(args)
    raw = tester.model.module if hasattr(tester.model, "module") else tester.model
    model = ADiFWorldModel(raw, cfg).to(tester.device).eval()
    loader, _ = tester._build_eval_loader("train", enable_mask=False)
    device = next(model.parameters()).device
    cuts = (3, 6)
    out = Path(args.log_dir) / args.exp_name
    out.mkdir(parents=True, exist_ok=False)
    totals = {}
    keys = set()
    episodes = set()
    with torch.no_grad(), (out / "clips.jsonl").open("x", encoding="utf-8") as sink:
        for i, batch in enumerate(itertools.islice(loader, args.eval_num_batches)):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            for key in batch["__key__"]:
                if key in keys:
                    raise ValueError(f"Repeated clip in pilot: {key}")
                keys.add(key)
                episodes.add(key.rsplit("-", 1)[0])

            def predict(view):
                # PTv3 shuffles serialization orders even during evaluation.
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(args.seed + i)
                    with torch.autocast(device_type=device.type, dtype=tester.amp_dtype, enabled=device.type == "cuda"):
                        return model(view, training=False)["scene_flows"].float()

            for variant in ("odf_no_graph", "odf_prefix"):
                model.cfg.det_variant = variant
                factual, replay = predict(batch), predict(batch)
                for cut in cuts:
                    changed = predict(hold_after(batch, cut))
                    aggregate = totals.setdefault(f"{variant}/cut{cut}", {})
                    for row in scored_rows(batch, factual, replay, changed, cut, variant):
                        sink.write(json.dumps(row, allow_nan=False) + "\n")
                        for name, (value, n) in row["stats"].items():
                            count = aggregate.setdefault(name, [0., 0])
                            count[0] += value
                            count[1] += n
            model.cfg.det_variant = "odf_no_graph"
            # The full-plan teacher is evaluated once at each diagonal element.
            # Score only factual rollouts here; the altered suffix has no recorded GT.
            diagonal = prefix_diagonal(batch, predict)
            gt = batch["gt_scene_flows"]
            valid = (batch["scene_supervised_mask"].reshape(gt.shape[:-1]).bool()
                     & batch["scene_exists"].reshape(gt.shape[:-1]).bool()
                     & ~batch["scene_context_mask"].reshape(gt.shape[:-1]).bool())
            error = (diagonal - gt).norm(dim=-1)
            aggregate = totals.setdefault("prefix_diagonal", {})
            for j, key in enumerate(batch["__key__"]):
                stats = {}
                for group, field in (("moving", "scene_moved_mask"), ("static", "scene_static_mask")):
                    mask = valid & batch[field].reshape(gt.shape[:-1]).bool()
                    name = f"{group}/factual_epe"
                    value, n = masked_stat(error[j, 1:], mask[j, 1:])
                    stats[name] = [value, n]
                    count = aggregate.setdefault(name, [0., 0])
                    count[0] += value
                    count[1] += n
                sink.write(json.dumps({"key": str(key), "model": "prefix_diagonal", "stats": stats}) + "\n")
        if not keys:
            raise ValueError("Empty pilot")
    report = {"split": "train", "weights": str(cfg.adif_ckpt), "checkpoint_sha256": hashlib.sha256(
                  Path(cfg.adif_ckpt).read_bytes()).hexdigest(),
              "pointworld_checkpoint": str(args.model_path), "seed": args.seed, "batch": args.batch_size,
              "requested_batches": args.eval_num_batches, "clips": len(keys), "episodes": len(episodes),
              "clips_per_task": dict(Counter(key.split("_")[0] for key in keys)),
              "units": "mm, pooled over scored point-frames", "totals_m_and_counts": totals,
              "metrics_mm": {k: {name: 1000 * value / n if n else None for name, (value, n) in data.items()}
                             for k, data in totals.items()}}
    temp = out / "summary.json.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, out / "summary.json")
    print(json.dumps(report["metrics_mm"], indent=2), flush=True)


if __name__ == "__main__":
    main()
