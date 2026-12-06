# Codex Execution Handoff Guide (7× NVIDIA H200 NVL @ `10.8.5.10:24713`)

This codebase (`ADiF`) is **100% implemented and GPU unit-tested**. Your job as the execution agent (Codex) is to **download the datasets/checkpoints, run the E0 manifest reconciliation, and execute Stages E0 → E5** following the strict scientific gates below.

---

## 0. Critical Server Disk Rule (READ FIRST!)

On `10.8.5.10:24713`:
- `/` (`32 GB`) and `/root/sitonai-tmp` (`30 GB`) are **100% FULL (0 bytes free)**, and `/root/siton-pub` is mounted **read-only**! Never write to `/tmp`, `/root/.cache`, or `/root/siton-pub`.
- Always source `scripts/env_h200_paths.sh` at the start of **every** shell session:
  ```bash
  cd /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF
  source scripts/env_h200_paths.sh
  ```
- Storage layout configured by `env_h200_paths.sh`:
  - **Persistent 8.5 TB Writable Storage (`/root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif`)**: Conda env, raw HDF5 packages, `wds/behavior_dev8_wds` WebDataset shards, `PointWorld_models` & `DINOv3` checkpoints, logs, HF/pip/torch caches.
  - **114 GB RAM-Disk (`/dev/shm/adif_tmp`)**: Ultra-fast `TMPDIR` and `TRITON_CACHE_DIR` (can also hold hot Dev-8 WDS shards if needed).

---

## 1. Environment & Pretrained Weights Setup

1. Create `pointworld-env` in persistent storage:
   ```bash
   source scripts/env_h200_paths.sh
   CONDA_BIN=/root/siton-data-95873922dc054c44bdb7101cec2c70bb/conda/bin/conda
   $CONDA_BIN env create --prefix "${ADIF_PERSIST_ROOT}/envs/pointworld-env" \
     -f "${POINTWORLD_ROOT}/environments/train_eval.yml"
   $CONDA_BIN run --prefix "${ADIF_PERSIST_ROOT}/envs/pointworld-env" pip install \
     huggingface_hub==0.26.2 --no-cache-dir
   $CONDA_BIN run --prefix "${ADIF_PERSIST_ROOT}/envs/pointworld-env" pip install \
     timm==1.0.19 --no-deps --no-cache-dir
   $CONDA_BIN run --prefix "${ADIF_PERSIST_ROOT}/envs/pointworld-env" pip install \
     flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
   $CONDA_BIN run --prefix "${ADIF_PERSIST_ROOT}/envs/pointworld-env" pip install \
     networkx==3.4.2 --no-deps --no-cache-dir
   ```
2. Download official `PointWorld_models` (`large-droid+behavior/model-best.pt` and `small-droid/model-best.pt`):
   ```bash
   huggingface-cli download nvidia/PointWorld_models \
     --local-dir "${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models"
   ```
3. Place `dinov3_vitl16_pretrain_*.pth` under `${POINTWORLD_ROOT}/third_party/dinov3/checkpoints/`.

---

## 2. Stage E0: Dev-8 Download, Manifest Reconciliation & Baseline Diagnosis

1. **Download 8 representative BEHAVIOR tasks first** (do NOT pull all 1.55 TB before E1–E3 pass!):
   - Download metadata / initial 8–10 task folders from `nvidia/PointWorld-BEHAVIOR` into `${ADIF_PERSIST_ROOT}/datasets/behavior_raw`.
   - Run our data-driven profiler to pick the 8 highest multi-mesh interaction + control tasks:
     ```bash
     python -m adif.data_tools.select_dev8_tasks \
       --h5_root "${ADIF_PERSIST_ROOT}/datasets/behavior_raw/flows" \
       --out_json "${ADIF_PERSIST_ROOT}/manifests/dev8_tasks.json"
     ```
2. **Fix the Official Split Manifest Key Mismatch** (`task-XXXX_episode_YYYYYYYY` vs `<task_name>_<timestamp>`):
   ```bash
   python -m adif.data_tools.manifest_mapper \
     --h5_root "${ADIF_PERSIST_ROOT}/datasets/behavior_raw/flows" \
     --paper_manifest "${ADIF_PERSIST_ROOT}/code/PointWorld_data/manifests/behavior_paper_split_manifest.json" \
     --output_manifest "${ADIF_PERSIST_ROOT}/manifests/behavior_reconciled_manifest.json" \
     --report_json "${ADIF_PERSIST_ROOT}/manifests/manifest_coverage_report.json"
   ```
3. **Convert Dev-8 HDF5 to Fast Local NVMe WDS** (`${ADIF_WDS_ROOT}/behavior_dev8_wds`):
   ```bash
   cd "${ADIF_PERSIST_ROOT}/code/PointWorld_data"
   python convert_wds.py \
     --input_dir "${ADIF_PERSIST_ROOT}/datasets/behavior_raw/flows" \
     --output_dir "${ADIF_WDS_ROOT}/behavior_dev8_wds" \
     --domain behavior \
     --manifest "${ADIF_PERSIST_ROOT}/manifests/behavior_reconciled_manifest.json"
   ```
4. **Run E0 Official Baseline Reproduction & Cross-Region Residual Correlation Diagnosis**:
   ```bash
   cd "${ADIF_CODE_ROOT}"
   CUDA_VISIBLE_DEVICES=0 python diagnose_e0.py \
     --pointworld_root="${POINTWORLD_ROOT}" \
     --model_path="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt" \
     --domains=behavior \
     --data_dirs="${ADIF_WDS_ROOT}/behavior_dev8_wds" \
     --norm_stats_path="${POINTWORLD_ROOT}/stats/droid_behavior" \
     --batch_size=8 \
     --eval_num_batches=-1 \
     --log_dir="${ADIF_PERSIST_ROOT}/logs/e0" \
     --exp_name="e0_official_large"
   ```

---

## 3. Stage E1 → E3 Execution & Go/No-Go Gates

### Stage E1: Deterministic Factorization & Interaction Graph (7×H200 Concurrent)
```bash
bash scripts/run_e1_7xh200.sh
```
- **Go/No-Go Gate 1**: `e1_adif_det` must beat `e1_residual_mlp` on `l2_moved/mean` and `secondary_indirect_moved_l2` without degrading `l2_static/mean`. Run 3 seeds (`SEED=42,43,44`).

### Stage E2 & E3: Equal-256D-Budget Stochastic Coupling + Shuffle Knock-Out
```bash
DET_CKPT="${ADIF_PERSIST_ROOT}/logs/e1_deterministic/e1_adif_det_s42/adif_head_best.pt" \
  bash scripts/run_e2_e3_7xh200.sh
```
Then run full evaluation + Region-Shuffling Counterfactual on every trained variant:
```bash
for VAR in heteroscedastic_point global_latent low_rank node_stochastic directed_edge_indep ce_asc; do
  CUDA_VISIBLE_DEVICES=0 python eval_adif.py \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt" \
    --det_head_ckpt="${ADIF_PERSIST_ROOT}/logs/e1_deterministic/e1_adif_det_s42/adif_head_best.pt" \
    --adif_ckpt="${ADIF_PERSIST_ROOT}/logs/e2_e3_stochastic/e3_${VAR}_s42/adif_head_best.pt" \
    --domains=behavior \
    --data_dirs="${ADIF_WDS_ROOT}/behavior_dev8_wds" \
    --norm_stats_path="${POINTWORLD_ROOT}/stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=-1 \
    --num_eval_samples=32 \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${VAR}" \
    --log_dir="${ADIF_PERSIST_ROOT}/logs/eval_e3" \
    --exp_name="eval_${VAR}_s42"
done
```
- **Go/No-Go Gate 2**:
  - **Plan A (Full Probabilistic Paper)**: `ce_asc` achieves lower `spatial_voxel/vs_intact` (and `cross_object/vs_intact`) than `node_stochastic` and `low_rank`, AND `pairing_gain = vs_shuffled - vs_intact > 0` with 95% episode bootstrap CI excluding 0. Proceed to 10%/25%/50%/100% data-efficiency curves (`--train_frac` in `convert_wds.py`), full 43-task BEHAVIOR, E4 joint fine-tuning (`--adif_stage=e4_joint --unfreeze_last_ptv3_dec=true`), and `PointWorld-DROID` evaluation!
  - **Plan B (Deterministic Factorization Paper)**: If E1 wins clearly on `l2_moved/mean` and `Link Drift` while E3 ties `low_rank`, pivot to scaling `adif_det` across full BEHAVIOR + DROID + multi-step rollouts.
