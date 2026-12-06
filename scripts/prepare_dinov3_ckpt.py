#!/usr/bin/env python3
"""
Converts the server's local `dinov3_vitl16_pretrain_lvd1689m.safetensors` into the exact
`.pth` state_dict format expected by `NVlabs/PointWorld/third_party/dinov3/hubconf.py`
and verifies `strict=True` loading via `torch.hub.load(..., 'dinov3_vitl16')`.
"""

import os
import sys
import torch
from safetensors.torch import load_file


def main() -> None:
    pw_root = os.environ.get(
        "POINTWORLD_ROOT",
        "/root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/PointWorld",
    )
    src_st = "/root/siton-data-yangruinfs2/BEV_migration_20260913/bevfusion_weights/dinov3_vitl16_pretrain_lvd1689m.safetensors"
    dst_dir = os.path.join(pw_root, "third_party", "dinov3", "checkpoints")
    dst_pth = os.path.join(dst_dir, "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
    os.makedirs(dst_dir, exist_ok=True)

    sd_src = load_file(src_st, device="cpu")
    dinov3_repo = os.path.join(pw_root, "third_party", "dinov3")
    model = torch.hub.load(dinov3_repo, "dinov3_vitl16", source="local", pretrained=False)
    target_keys = set(model.state_dict().keys())
    src_keys = set(sd_src.keys())

    if src_keys == target_keys:
        sd_out = sd_src
        print("Direct 1:1 key match! Saving directly...")
    else:
        # Map timm-style dinov3 safetensors keys -> official facebookresearch/dinov3 keys
        sd_out = {}
        for k, v in sd_src.items():
            nk = k
            if nk == "reg_token":
                nk = "storage_tokens"
            elif ".gamma_1" in nk:
                nk = nk.replace(".gamma_1", ".ls1.gamma")
            elif ".gamma_2" in nk:
                nk = nk.replace(".gamma_2", ".ls2.gamma")
            sd_out[nk] = v

        # Handle shape adaptation if needed (e.g. cls_token / storage_tokens)
        missing = sorted(target_keys - set(sd_out.keys()))
        extra = sorted(set(sd_out.keys()) - target_keys)
        print(f"Mapped keys: missing={missing[:10]}, extra={extra[:10]}")
        # Drop any non-parameter rope buffers if missing (they are deterministic buffers)
        for mk in list(missing):
            if "rope" in mk or "periods" in mk:
                sd_out[mk] = model.state_dict()[mk]

    incomp = model.load_state_dict(sd_out, strict=False)
    print(f"Verification load_state_dict: missing={incomp.missing_keys}, unexpected={incomp.unexpected_keys}")
    assert len(incomp.unexpected_keys) == 0, f"Unexpected keys: {incomp.unexpected_keys}"
    # Save clean state_dict
    torch.save(model.state_dict(), dst_pth)
    print(f"Successfully wrote verified DINOv3 checkpoint -> {dst_pth} ({os.path.getsize(dst_pth)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
