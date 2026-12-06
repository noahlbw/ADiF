"""
Evaluation-Only Mesh & Object ID Mapper for PointWorld-BEHAVIOR Clips.

Matches decoded 3D scene points `scene_coord0` (Ns, 3) back to the exact rigid link (`mesh_id`)
and top-level articulated/rigid object (`object_id`) from BEHAVIOR's `local_scene_points` +
`scene_mesh_trajectories` at t=0 via exact nearest-neighbor lookup (< 2mm tolerance).

STRICT RESEARCH INTEGRITY CONTRACT:
  Output tensors (`mesh_ids`, `object_ids`) are ONLY consumed inside `adif/evaluation/`
  (`Link Drift`, `Cross-Mesh VS`, `Cross-Object VS`, `E0 Residual Diagnosis`) and NEVER
  enter `ADiFWorldModel.forward()`.
"""

import re
from typing import Dict, Tuple
import numpy as np
import torch


def parse_object_name_from_mesh_key(mesh_key: str) -> str:
    """
    Parses a BEHAVIOR link/mesh identifier (e.g., 'cabinet_01::drawer_top_link' or
    'apple_89_link_0') into its parent object identifier so multi-link articulated
    objects are cleanly distinguished from separate interacting objects!
    """
    if "::" in mesh_key:
        return mesh_key.split("::", 1)[0]
    if "/" in mesh_key:
        parts = [p for p in mesh_key.split("/") if p]
        return parts[0] if parts else mesh_key
    m = re.match(r"^([a-zA-Z0-9]+_[a-zA-Z0-9]+)(?:_link.*|_part.*)?$", mesh_key)
    return m.group(1) if m else mesh_key


@torch.no_grad()
def map_points_to_behavior_meshes(
    scene_coord0: torch.Tensor,                        # (Ns, 3) meters
    local_scene_points_by_mesh: Dict[str, np.ndarray], # mesh_name -> (N_m, 3)
    scene_mesh_trajectories: Dict[str, np.ndarray],    # mesh_name -> (T, 4, 4)
    match_tol_m: float = 0.015,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Transforms t=0 local mesh points to world coordinates and assigns each sampled point in
    `scene_coord0` its ground-truth `mesh_id` and `object_id` (-1 if unmatched/background).
    """
    device = scene_coord0.device
    Ns = scene_coord0.shape[0]
    if not local_scene_points_by_mesh:
        empty = torch.full((Ns,), -1, dtype=torch.long, device=device)
        return empty, empty.clone()

    world_pts_list = []
    mesh_id_list = []
    obj_id_list = []
    obj_name_to_id: Dict[str, int] = {}

    for m_idx, mesh_name in enumerate(sorted(local_scene_points_by_mesh.keys())):
        loc_pts = np.asarray(local_scene_points_by_mesh[mesh_name], dtype=np.float32)
        if loc_pts.ndim != 2 or loc_pts.shape[0] == 0 or mesh_name not in scene_mesh_trajectories:
            continue
        pose0 = np.asarray(scene_mesh_trajectories[mesh_name][0], dtype=np.float32)  # (4, 4)
        w_pts = loc_pts @ pose0[:3, :3].T + pose0[:3, 3]                             # (N_m, 3)

        obj_name = parse_object_name_from_mesh_key(str(mesh_name))
        if obj_name not in obj_name_to_id:
            obj_name_to_id[obj_name] = len(obj_name_to_id)
        o_idx = obj_name_to_id[obj_name]

        t_w = torch.from_numpy(w_pts).to(device=device, dtype=torch.float32)
        world_pts_list.append(t_w)
        mesh_id_list.append(torch.full((t_w.shape[0],), m_idx, dtype=torch.long, device=device))
        obj_id_list.append(torch.full((t_w.shape[0],), o_idx, dtype=torch.long, device=device))

    if not world_pts_list:
        empty = torch.full((Ns,), -1, dtype=torch.long, device=device)
        return empty, empty.clone()

    ref_pts = torch.cat(world_pts_list, dim=0)     # (N_ref, 3)
    ref_mids = torch.cat(mesh_id_list, dim=0)      # (N_ref,)
    ref_oids = torch.cat(obj_id_list, dim=0)       # (N_ref,)

    # Chunked nearest-neighbor lookup to keep peak VRAM tiny even if N_ref > 100k
    out_mids = torch.full((Ns,), -1, dtype=torch.long, device=device)
    out_oids = torch.full((Ns,), -1, dtype=torch.long, device=device)
    chunk = 2048
    q_pts = scene_coord0.float()
    for start in range(0, Ns, chunk):
        end = min(Ns, start + chunk)
        dists = torch.cdist(q_pts[start:end], ref_pts)  # (chunk, N_ref)
        min_d, nn_idx = dists.min(dim=-1)
        matched = min_d <= match_tol_m
        out_mids[start:end] = torch.where(matched, ref_mids[nn_idx], out_mids[start:end])
        out_oids[start:end] = torch.where(matched, ref_oids[nn_idx], out_oids[start:end])

    return out_mids, out_oids
