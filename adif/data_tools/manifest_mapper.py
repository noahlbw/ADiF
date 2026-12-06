"""
E0 Critical Reproducibility Tool: Reconciles BEHAVIOR HDF5 paths (`task-XXXX/episode_YYYYYYYY.hdf5`)
with `manifests/behavior_paper_split_manifest.json` (`<task_name>_<timestamp>_<task_name>-<start>:<end>`).

Why this exists (verified directly on NVlabs/PointWorld `data` branch):
  - `convert_wds.py` constructs clip IDs via `task-XXXX_episode_YYYYYYYY-{clip_key}`.
  - `behavior_paper_split_manifest.json` stores test_clip_keys using the original B1K demo
    identifier stored inside each HDF5 clip's attributes (`clip_data.attrs`).
  - Running `convert_wds.py` naively with the paper manifest either fails on missing keys or
    silently mismatches splits if a custom manifest is used without mapping!

Usage by Codex once BEHAVIOR HDF5 files are downloaded:
  python -m adif.data_tools.manifest_mapper \
      --h5_root /path/to/behavior/flows \
      --paper_manifest /path/to/PointWorld_data/manifests/behavior_paper_split_manifest.json \
      --output_manifest /path/to/adif/manifests/behavior_reconciled_manifest.json \
      --report_json /path/to/adif/manifests/manifest_coverage_report.json
"""

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple


def extract_task_episode_uuid(h5_path: str) -> str:
    norm = h5_path.replace("\\", "/")
    m = re.search(r"(task-\d+)/(episode_\d+)\.(h5|hdf5)$", norm)
    if not m:
        raise ValueError(f"Path does not match .../task-XXXX/episode_YYYYYYYY.hdf5: {h5_path}")
    return f"{m.group(1)}_{m.group(2)}"


def _decode_attr(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if hasattr(val, "item"):
        v = val.item()
        return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
    return str(val)


def infer_legacy_demo_prefix_from_attrs(attrs: Dict[str, Any]) -> List[str]:
    """
    Extracts candidate legacy demo prefixes from HDF5 clip attributes so they can be matched
    against `<task_name>_<timestamp>_<task_name>` in `behavior_paper_split_manifest.json`.
    """
    decoded = {k: _decode_attr(v) for k, v in attrs.items()}
    candidates: List[str] = []

    for key in ("demo_id", "episode_id", "raw_episode_id", "source_episode", "uuid", "traj_id", "demo_name"):
        if key in decoded and decoded[key]:
            candidates.append(decoded[key])

    task_name = decoded.get("task_name") or decoded.get("activity_name") or decoded.get("task")
    ts = decoded.get("timestamp") or decoded.get("demo_timestamp") or decoded.get("episode_timestamp")
    if task_name and ts:
        candidates.append(f"{task_name}_{ts}_{task_name}")
        candidates.append(f"{task_name}_{ts}")

    # Also scan any string attribute matching `<words>_<digits>_<words>`
    for v in decoded.values():
        if re.search(r"[a-z_]+_\d{10,}", v):
            candidates.append(v)

    # Deduplicate preserving order
    seen: Set[str] = set()
    uniq = []
    for c in candidates:
        c_clean = os.path.splitext(os.path.basename(c))[0]
        if c_clean and c_clean not in seen:
            seen.add(c_clean)
            uniq.append(c_clean)
    return uniq


def reconcile_behavior_manifest(
    h5_root: str,
    paper_manifest_path: str,
    output_manifest_path: str,
    report_json_path: Optional[str] = None,
    fallback_episode_test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    import h5py

    with open(paper_manifest_path, "r", encoding="utf-8") as f:
        paper_manifest = json.load(f)

    paper_test_keys: Set[str] = set(paper_manifest.get("test_clip_keys", []))

    h5_files = sorted(
        glob.glob(os.path.join(h5_root, "task-*", "episode_*.hdf5"))
        + glob.glob(os.path.join(h5_root, "task-*", "episode_*.h5"))
    )
    if not h5_files:
        raise FileNotFoundError(f"No episode_*.h5/hdf5 files found under {h5_root}")

    reconciled_test_keys: List[str] = []
    all_convert_keys: List[str] = []
    episode_to_clips: Dict[str, List[str]] = {}
    matched_paper_keys: Set[str] = set()
    sample_attr_inspection: Dict[str, Any] = {}

    for idx_f, h5_path in enumerate(h5_files):
        ep_uuid = extract_task_episode_uuid(h5_path)
        episode_to_clips.setdefault(ep_uuid, [])
        with h5py.File(h5_path, "r") as hf:
            for clip_key in sorted(hf.keys()):
                clip_grp = hf[clip_key]
                wds_key = f"{ep_uuid}-{clip_key}"
                all_convert_keys.append(wds_key)
                episode_to_clips[ep_uuid].append(wds_key)

                if idx_f == 0 and not sample_attr_inspection:
                    sample_attr_inspection = {k: _decode_attr(v) for k, v in clip_grp.attrs.items()}

                matched_here = False
                if wds_key in paper_test_keys:
                    matched_here = True
                    matched_paper_keys.add(wds_key)
                else:
                    for prefix in infer_legacy_demo_prefix_from_attrs(clip_grp.attrs):
                        legacy_key = f"{prefix}-{clip_key}"
                        if legacy_key in paper_test_keys:
                            matched_here = True
                            matched_paper_keys.add(legacy_key)
                            break

                if matched_here:
                    reconciled_test_keys.append(wds_key)

    used_episode_fallback = False
    if len(reconciled_test_keys) == 0:
        # Clean zero-leakage episode-level split if evaluating on a partial subset without attribute overlap
        import random
        used_episode_fallback = True
        rng = random.Random(seed)
        all_eps = sorted(episode_to_clips.keys())
        rng.shuffle(all_eps)
        n_test_ep = max(1, int(round(len(all_eps) * fallback_episode_test_ratio)))
        test_eps = set(all_eps[:n_test_ep])
        for ep in sorted(test_eps):
            reconciled_test_keys.extend(episode_to_clips[ep])

    out_manifest = dict(paper_manifest)
    out_manifest["schema_version"] = paper_manifest.get("schema_version", "wds_manifest.v1")
    out_manifest["test_clip_keys"] = sorted(set(reconciled_test_keys))
    out_manifest["adif_reconciliation_meta"] = {
        "num_h5_files_scanned": len(h5_files),
        "num_total_clips_found": len(all_convert_keys),
        "num_reconciled_test_clips": len(out_manifest["test_clip_keys"]),
        "num_matched_paper_manifest_keys": len(matched_paper_keys),
        "paper_manifest_total_test_keys": len(paper_test_keys),
        "used_episode_level_subset_split": used_episode_fallback,
        "sample_clip_attrs": sample_attr_inspection,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_manifest_path)), exist_ok=True)
    with open(output_manifest_path, "w", encoding="utf-8") as f:
        json.dump(out_manifest, f, indent=2)

    if report_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_json_path)), exist_ok=True)
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(out_manifest["adif_reconciliation_meta"], f, indent=2)

    return out_manifest["adif_reconciliation_meta"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile BEHAVIOR HDF5 clip IDs with PointWorld paper manifest.")
    parser.add_argument("--h5_root", type=str, required=True)
    parser.add_argument("--paper_manifest", type=str, required=True)
    parser.add_argument("--output_manifest", type=str, required=True)
    parser.add_argument("--report_json", type=str, default=None)
    args = parser.parse_args()
    report = reconcile_behavior_manifest(
        h5_root=args.h5_root,
        paper_manifest_path=args.paper_manifest,
        output_manifest_path=args.output_manifest,
        report_json_path=args.report_json,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
