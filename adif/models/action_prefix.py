"""Robot plan interventions on the packed NVlabs/PointWorld release inputs."""
import torch


def _release_difference(x):
    """Midpoint derivative on the 11-frame release horizon, with one-sided ends."""
    return torch.cat((x[:, 1:2] - x[:, :1], (x[:, 2:] - x[:, :-2]) * .5,
                      x[:, -1:] - x[:, -2:-1]), dim=1)


def hold_after(batch, last):
    """Keep frames 0..last and hold the last robot pose and gripper command thereafter.

    Scene features contain the *whole* gripper and scene-to-robot distance sequences.
    Rebuild them as well as the centered robot derivatives before encoding the scene.
    Targets remain the observed rollout and are valid only up to the intervention.
    """
    robot = batch["robot_flows"]
    steps = robot.shape[1]
    if not 0 <= last < steps or steps < 4:
        raise ValueError("Expected a release horizon of at least four frames and a cutoff within it")
    if last == steps - 1:
        return batch
    features = batch["robot_features"]
    scene = batch["scene_features"]
    grippers = features.shape[-1] - 15
    if grippers not in (1, 2) or scene.shape[-1] != 9 + (grippers + 1) * steps:
        raise ValueError("Expected the release xyz/color/normal/gripper/motion feature layout")
    frames = torch.arange(steps, device=robot.device).clamp_max(last)
    updated = batch.copy()
    updated.pop("_precomputed_encoded_scene_feat0", None)
    positions = robot.index_select(1, frames)
    updated["robot_flows"] = positions
    updated["robot_exists"] = batch["robot_exists"].index_select(1, frames)
    velocity = _release_difference(positions)
    updated["robot_features"] = torch.cat((features[..., :-6].index_select(1, frames),
                                           velocity, _release_difference(velocity)), -1)
    # Each distance already uses the original (unsampled) robot point cloud at that frame.
    gripper = scene[..., 9:9 + steps * grippers].unflatten(-1, (steps, grippers))
    dist = scene[..., -steps:]
    updated["scene_features"] = torch.cat((scene[..., :9], gripper.index_select(-2, frames).flatten(-2),
                                           dist.index_select(-1, frames)), -1)
    return updated


def robot_features_to_date(batch):
    """Recompute release derivative channels using only the current and previous poses."""
    pos = batch["robot_flows"]
    zero = torch.zeros_like(pos[:, :1])
    velocity = torch.cat((zero, pos[:, 1:] - pos[:, :-1]), 1)
    acceleration = torch.cat((zero, velocity[:, 1:] - velocity[:, :-1]), 1)
    return torch.cat((batch["robot_features"][..., :-6], velocity, acceleration), -1)


def prefix_diagonal(batch, predict):
    """Causal reference from a deterministic full-plan predictor; one call per forecast step.

    predict(view) returns absolute [batch,time,points,3] positions. Its random draws
    should be held common across plans when the underlying backbone is stochastic.
    """
    frames = [batch["scene_flows"][:, 0]]
    for step in range(1, batch["robot_flows"].shape[1]):
        forecast = predict(hold_after(batch, step))
        frames.append(forecast[:, step])
    return torch.stack(frames, dim=1)
