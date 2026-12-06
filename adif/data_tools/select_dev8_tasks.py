"""
Data-Driven BEHAVIOR-Dev8 Task Selector & Episode-Level Zero-Leakage Validation Split Builder.

Instead of guessing task IDs by name, scans downloaded BEHAVIOR `task-XXXX` directories
(using `scene_mesh_trajectories` in HDF5) to measure:
  - Clip count & episode count,
  - Fraction of moving meshes per clip,
  - Multi-object / multi-link co-movement frequency (essential for testing H2 & H3!),
  - Low-contact / background-dominant negative control rate.
Outputs a balanced 8-task development subset + strict episode-isolated `dev_val` split!
"""

import argparse
import glob
import json
import os
import random
from typing import Any, Dict, List
import numpy as np


def profile_behavior_tasks(h5_root: str, max_episodes_per_task: int = 10) -> List[Dict[str, Any]]:
    import h5py

    task_dirs = sorted(glob.glob(os.path.join(h5_root, "task-*")))
    profiles: List[Dict[str, Any]] = []

    for tdir in task_dirs:
        task_id = os.path.basename(tdir)
        ep_files = sorted(
            glob.glob(os.path.join(tdir, "episode_*.hdf5")) + glob.glob(os.path.join(tdir, "episode_*.h5"))
        )
        if not ep_files:
            continue

        clip_count = 0
        multi_mesh_moving_clips = 0
        any_moving_clips = 0
        task_name_hint = ""

        for ep_path in ep_files[:max_episodes_per_task]:
            with h5py.File(ep_path, "r") as hf:
                for ck in hf.keys():
                    clip_count += 1
                    grp = hf[ck]
                    if not task_name_hint:
                        for ak in ("task_name", "activity_name", "task"):
                            if ak in grp.attrs:
                                raw = grp.attrs[ak]
                                task_name_hint = raw.decode() if isinstance(raw, bytes) else str(raw)
                                break
                    if "scene_mesh_trajectories" in grp:
                        m_grp = grp["scene_mesh_trajectories"]
                        moving_meshes = 0
                        for m_name in m_grp.keys():
                            poses = m_grp[m_name][:]  # (T, 4, 4)
                            trans_disp = np.linalg.norm(poses[-1, :3, 3] - poses[0, :3, 3])
                            rot_disp = np.linalg.norm(poses[-1, :3, :3] - poses[0, :3, :3])
                            if trans_disp > 0.015 or rot_disp > 0.05:
                                moving_meshes += 1
                        if moving_meshes >= 1:
                            any_moving_clips += 1
                        if moving_meshes >= 2:
                            multi_mesh_moving_clips += 1

        denom = max(1, clip_count)
        profiles.append(
            {
                "task_id": task_id,
                "task_name_hint": task_name_hint,
                "num_episodes": len(ep_files),
                "sampled_clips": clip_count,
                "moving_clip_ratio": any_moving_clips / denom,
                "multi_mesh_interaction_ratio": multi_mesh_moving_clips / denom,
            }
        )

    profiles.sort(key=lambda x: x["multi_mesh_interaction_ratio"], reverse=True)
    return profiles


def pick_balanced_dev8(profiles: List[Dict[str, Any]], k_total: int = 8) -> List[str]:
    if len(profiles) <= k_total:
        return [p["task_id"] for p in profiles]
    # Top 6 highest multi-mesh interaction tasks + 1 medium task + 1 low-motion control task
    high = [p["task_id"] for p in profiles[: max(1, k_total - 2)]]
    mid = [profiles[len(profiles) // 2]["task_id"]]
    low = [profiles[-1]["task_id"]]
    chosen = []
    for tid in high + mid + low:
        if tid not in chosen:
            chosen.append(tid)
    return chosen[:k_total]


def build_episode_dev_val_split(
    train_clip_keys: List[str],
    val_episode_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Splits training clips into `dev_train` and `dev_val` strictly at the EPISODE level
    so overlapping 11-frame clips from the same episode NEVER straddle train and val!
    """
    ep_map: Dict[str, List[str]] = {}
    for ck in train_clip_keys:
        ep_prefix = ck.rsplit("-", 1)[0]
        ep_map.setdefault(ep_prefix, []).append(ck)

    eps = sorted(ep_map.keys())
    rng = random.Random(seed)
    rng.shuffle(eps)
    n_val = max(1, int(round(len(eps) * val_episode_ratio)))
    val_eps = set(eps[:n_val])

    dev_train, dev_val = [], []
    for ep, clips in ep_map.items():
        if ep in val_eps:
            dev_val.extend(clips)
        else:
            dev_train.extend(clips)

    return {"dev_train": sorted(dev_train), "dev_val": sorted(dev_val)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile BEHAVIOR tasks and select Dev-8 subset.")
    parser.add_argument("--h5_root", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--num_tasks", type=int, default=8)
    args = parser.parse_args()

    profiles = profile_behavior_tasks(args.h5_root)
    dev_tasks = pick_balanced_dev8(profiles, k_total=args.num_tasks)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    payload = {"selected_dev_tasks": dev_tasks, "task_profiles": profiles}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Selected {len(dev_tasks)} tasks: {','.join(dev_tasks)}")


if __name__ == "__main__":
    main()
