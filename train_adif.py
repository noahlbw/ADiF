#!/usr/bin/env python3
"""
ADiF Training Entrypoint (Supports Single-GPU and 7xH200 Torchrun DDP across E1, E2/E3, E4).

Hooks cleanly into NVlabs/PointWorld's official Trainer, DataLoader, WDS pipeline, AMP,
and WandB logging without altering PointWorld's source files or checkpoint schema:
  1. Loads official `large-droid+behavior/model-best.pt` into stock `BaseModel` (passing
     PointWorld's strict state_dict key check).
  2. Wraps `BaseModel` inside `ADiFWorldModel` with stage-specific freeze discipline
     (E1: deterministic head only; E2/E3: frozen center mu + 256D stochastic head only;
      E4: joint fine-tuning).
  3. Saves lightweight ADiF head checkpoints (`adif_head_last.pt`, `adif_head_best.pt`, ~7.5 MB)
     alongside JSON metric summaries!
"""

import json
import os
import sys
import traceback
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from adif.pw_cli_bridge import parse_pw_and_adif_args
from adif.models.adif_world_model import ADiFWorldModel


def main() -> int:
    pw_args, adif_cfg = parse_pw_and_adif_args()
    # Always allow optimizer reset since we optimize ADiF head params on top of frozen PointWorld
    pw_args.allow_optimizer_reset = True

    from training.trainer import Trainer
    from utils import _print, NaNDetectionError

    class ADiFTrainer(Trainer):
        def __init__(self, args, cfg):
            self.adif_cfg = cfg
            self.best_eval_score = float("inf")
            super().__init__(args, inference_only=False)

            # Unwrap stock BaseModel (already initialized with official model-best.pt!)
            raw_pw = self.model.module if hasattr(self.model, "module") else self.model
            adif_model = ADiFWorldModel(raw_pw, cfg).to(self.device)

            if self.args.distributed:
                self.model = DDP(
                    adif_model,
                    device_ids=[self.device],
                    output_device=self.device,
                    find_unused_parameters=False,
                )
            else:
                self.model = adif_model

            # Reset training step counters for the fresh ADiF head run
            self.epoch_count = 0
            self.batch_count = 0
            self.curr_run_batch_count = 0
            self.sample_count = 0

            # Rebuild AdamW strictly over active stage's trainable parameters + Cosine Warmup LR
            self._create_optimizer()
            max_steps = max(100, int(getattr(self.args, "max_train_steps", 2000)))
            warmup_steps = max(20, int(0.05 * max_steps))
            base_lr = float(self.args.base_lr)
            min_lr_ratio = 0.05
            opt = self.optimizer
            orig_step = opt.step
            step_box = [0]

            def _cosine_warmup_step(*s_args, **s_kwargs):
                res = orig_step(*s_args, **s_kwargs)
                step_box[0] += 1
                s = step_box[0]
                if s <= warmup_steps:
                    scale = float(s) / float(warmup_steps)
                else:
                    prog = min(1.0, float(s - warmup_steps) / float(max(1, max_steps - warmup_steps)))
                    scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + __import__("math").cos(__import__("math").pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * scale
                return res

            opt.step = _cosine_warmup_step

            if self.rank == 0:
                summary = adif_model.trainable_parameter_summary()
                _print(
                    f"[ADiF Stage={cfg.stage} | Det={cfg.det_variant} | Stoch={cfg.stoch_variant}] "
                    f"Trainable={summary['trainable_params']:,} "
                    f"(Det={summary['det_head_params']:,}, Stoch={summary['stoch_head_params']:,})"
                )
                with open(os.path.join(self.save_dir, "adif_config.json"), "w", encoding="utf-8") as f:
                    json.dump({"adif_config": cfg.to_dict(), "param_summary": summary}, f, indent=2)

        def _unwrap_adif(self) -> ADiFWorldModel:
            return self.model.module if hasattr(self.model, "module") else self.model

        def load_checkpoint(self, checkpoint):
            if checkpoint is not None and "model" in checkpoint:
                from pointworld.checkpoint_contract import read_checkpoint_contract, train_domains_from_data_contract
                _, data_contract = read_checkpoint_contract(checkpoint, context="adif_train")
                ckpt_domains = train_domains_from_data_contract(data_contract, context="adif_train")
                req_domains = list(self.args.domains)
                if ckpt_domains and list(ckpt_domains) != req_domains:
                    idx = [ckpt_domains.index(d) for d in req_domains]
                    sd = dict(checkpoint["model"])
                    norm_keys = (
                        "norm_stats_per_step_mean",
                        "norm_stats_per_step_var",
                        "robot_norm_mean",
                        "robot_norm_var",
                        "scene_norm_mean",
                        "scene_norm_var",
                    )
                    for k in norm_keys:
                        for prefix in ("", "module."):
                            fk = prefix + k
                            if fk in sd and sd[fk].shape[0] == len(ckpt_domains):
                                sd[fk] = sd[fk][idx].clone()
                    checkpoint = dict(checkpoint)
                    checkpoint["model"] = sd
            return super().load_checkpoint(checkpoint)

        def save_adif_head_checkpoint(self, tag: str = "last", extra_metrics: dict = None) -> None:
            if self.args.distributed:
                dist.barrier()
            if self.rank == 0:
                payload = self._unwrap_adif().export_adif_state_dict()
                payload["batch_count"] = self.batch_count
                payload["epoch_count"] = self.epoch_count
                payload["sample_count"] = self.sample_count
                if extra_metrics:
                    payload["metrics"] = extra_metrics
                out_path = os.path.join(self.save_dir, f"adif_head_{tag}.pt")
                torch.save(payload, out_path)
                if getattr(self.args, "exp_name", None):
                    alias_path = os.path.join(self.log_dir, f"{self.args.exp_name}_adif_head_{tag}.pt")
                    torch.save(payload, alias_path)
                _print(f"[ADiF] Saved lightweight head checkpoint -> {out_path}")
            if self.args.distributed:
                dist.barrier()

        def full_eval(self, max_num_batches=1000):
            all_metrics = super().full_eval(max_num_batches=max_num_batches)
            # Pick stage-appropriate primary validation criterion for best checkpoint selection
            if self.adif_cfg.stage in ("e2_e3_stochastic",):
                key_candidates = ["full_eval/test/prob/es_weighted", "full_eval/train/prob/es_weighted"]
            else:
                key_candidates = [
                    "full_eval/test/behavior/l2_moved/mean",
                    "full_eval/test/l2_moved/mean",
                    "full_eval/train/l2_moved/mean",
                ]
            score = None
            for k in key_candidates:
                if k in all_metrics and all_metrics[k] == all_metrics[k]:
                    score = float(all_metrics[k])
                    break

            self.save_adif_head_checkpoint(tag="last", extra_metrics=all_metrics)
            if score is not None and score < self.best_eval_score:
                self.best_eval_score = score
                self.save_adif_head_checkpoint(tag="best", extra_metrics=all_metrics)

            if self.rank == 0:
                with open(os.path.join(self.save_dir, "eval_history.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"batch": self.batch_count, **all_metrics}) + "\n")
            return all_metrics

    trainer = None
    status = 1
    try:
        import wandb
        trainer = ADiFTrainer(pw_args, adif_cfg)
        status = trainer.train()
        trainer.full_eval(max_num_batches=getattr(pw_args, "num_eval_batches", 200))
    except KeyboardInterrupt:
        status = 130
    except NaNDetectionError as nan_err:
        _print(f"Stopped due to NaNDetectionError: {nan_err}")
        status = 2
    except Exception:
        traceback.print_exc()
        status = 1
    finally:
        if trainer is not None and trainer.rank == 0:
            try:
                import wandb
                wandb.finish(exit_code=status)
            except Exception:
                pass
        if getattr(pw_args, "distributed", False) and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    return status


if __name__ == "__main__":
    sys.exit(main())
