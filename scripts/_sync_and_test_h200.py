"""
Syncs local ADiF codebase to 10.8.5.10:24713, prepares NVlabs/PointWorld (main & data),
and executes the full ADiF GPU verification suite on an idle NVIDIA H200 NVL (GPU 2).
"""

import os
import sys
import paramiko


def mkdir_p(sftp_client, remote_dir: str) -> None:
    dirs = []
    cur = remote_dir
    while len(cur) > 1:
        dirs.append(cur)
        cur = os.path.dirname(cur).replace("\\", "/")
    for d in reversed(dirs):
        try:
            sftp_client.stat(d)
        except IOError:
            sftp_client.mkdir(d)


def main() -> int:
    local_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    remote_base = "/root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code"
    remote_adif = f"{remote_base}/ADiF"

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect("10.8.5.10", port=24713, username="root", password="gdcg@2026", timeout=15)
    sftp = ssh.open_sftp()

    uploaded = 0
    for dirpath, dirnames, filenames in os.walk(local_root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and not d.startswith(".")]
        rel_dir = os.path.relpath(dirpath, local_root).replace("\\", "/")
        target_dir = remote_adif if rel_dir == "." else f"{remote_adif}/{rel_dir}"
        mkdir_p(sftp, target_dir)
        for fn in filenames:
            if fn == "_sync_and_test_h200.py":
                continue
            lp = os.path.join(dirpath, fn)
            rp = f"{target_dir}/{fn}"
            with open(lp, "rb") as f:
                raw = f.read()
            if fn.endswith((".sh", ".py", ".md")):
                raw = raw.replace(b"\r\n", b"\n")
            with sftp.open(rp, "wb") as rf:
                rf.write(raw)
            if fn.endswith(".sh"):
                sftp.chmod(rp, 0o755)
            uploaded += 1
    sftp.close()
    print(f"[Sync] Uploaded {uploaded} files -> {remote_adif}")

    remote_cmd = f"""
set -e
source {remote_adif}/scripts/env_h200_paths.sh
if [ ! -d "${{POINTWORLD_ROOT}}/.git" ]; then
    echo "[Setup] Cloning NVlabs/PointWorld (main)..."
    git clone --depth 1 -b main https://github.com/NVlabs/PointWorld.git "${{POINTWORLD_ROOT}}"
fi
if [ ! -d "${{ADIF_PERSIST_ROOT}}/code/PointWorld_data/.git" ]; then
    echo "[Setup] Cloning NVlabs/PointWorld (data)..."
    git clone --depth 1 -b data https://github.com/NVlabs/PointWorld.git "${{ADIF_PERSIST_ROOT}}/code/PointWorld_data"
fi

# Locate Python interpreter with PyTorch + CUDA
PY_BIN=""
for cand in \
    /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/envs/urbanfusion3d-skysplat/bin/python \
    /root/siton-data-95873922dc054c44bdb7101cec2c70bb/conda/bin/python \
    $(which python3); do
    if [ -x "$cand" ] && "$cand" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        PY_BIN="$cand"
        break
    fi
done
echo "[H200 Test] Selected CUDA Python: $PY_BIN"
CUDA_VISIBLE_DEVICES=2 "$PY_BIN" "{remote_adif}/tests/test_adif_all.py"

# Also verify CLI bridge parses official NVlabs/PointWorld arguments.py cleanly!
"$PY_BIN" -c "
import sys
sys.path.insert(0, '{remote_adif}')
sys.argv = [
    'train_adif.py',
    '--pointworld_root', '{remote_base}/PointWorld',
    '--domains', 'behavior',
    '--batch_size', '16',
    '--adif_stage', 'e2_e3_stochastic',
    '--det_variant', 'adif_det',
    '--stoch_variant', 'ce_asc',
]
from adif.pw_cli_bridge import parse_pw_and_adif_args
pw_args, adif_cfg = parse_pw_and_adif_args()
print('[CLI Bridge Verified] pw_args.domains=', pw_args.domains, 'batch_size=', pw_args.batch_size, 'adif_cfg.stoch_variant=', adif_cfg.stoch_variant)
"
"""
    stdin, stdout, stderr = ssh.exec_command(remote_cmd)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    print(out)
    if err:
        print("STDERR:\n" + err, file=sys.stderr)
    ssh.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
