# ADiF: Action-Conditioned Dynamical Factorization and Shared Interaction Uncertainty for 3D Point-Flow World Models

Official research codebase for **ADiF**, built non-invasively on top of [NVlabs/PointWorld](https://github.com/NVlabs/PointWorld) (CVPR 2026 Highlight).

## Core Architecture & Innovations

1. **Action-Aware Overlapping Dynamical Factorization (`adif/models/odf_factorizer.py`)**:
   Decomposes dense 3D scene point clouds ($N_s \approx 12,000$) into $K=32$ overlapping local dynamical factors via Action-Biased Farthest Point Sampling, sparse $m=4$ local Sigmoid memberships $B_{ik} \in (0, 1)$, and an explicit background retention gate $b_{i0}$ that preserves static-background precision.
2. **Trajectory-Swept Action-Gated Interaction Graph (`adif/models/tag_graph.py`)**:
   Selects $E=64$ degree-capped undirected candidate edges using minimum predicted distance across the entire 10-step horizon (capturing delayed multi-step contacts) and modulates directed GRU message passing via explicit per-timestep robot gripper proximity and features (`padded_robot_features`).
3. **Covariance-Explicit Action-Induced Stochastic Coupling (`adif/models/ce_asc_head.py`)**:
   Assigns persistent shared latent variables $z_e \sim \mathcal{N}(0, I_4)$ to undirected candidate edges ($64 \times 4 = 256\text{D}$) with directional endpoint response matrices $L_{j,e,t}, L_{k,e,t} \in \mathbb{R}^{3\times 4}$, guaranteeing:
   - **Exact Center Invariance**: $\mathbb{E}_z[Y \mid P_0, A] \equiv \mu$,
   - **Closed-Form Cross-Region Covariance**: $\operatorname{Cov}(r_{j,t}, r_{k,t}) = g_{e,t}^2 L_{j,e,t} L_{k,e,t}^\top$.

## Equal-Budget Baselines Included Out-of-the-Box

- **Deterministic Refinement (`~1.8M` params)**: `residual_mlp`, `se3_grouping` (Lie-algebra $\mathfrak{so}(3)$ Rodrigues head), `slot_static`, `odf_no_graph`, `odf_static_graph`, `odf_random_graph`, `adif_det`.
- **Probabilistic Coupling (`256D` latent budget, `~1.86M` params, identical frozen $\mu$)**: `heteroscedastic_point`, `global_latent`, `low_rank`, `node_stochastic`, `directed_edge_indep`, `ce_asc_resampled`, `ce_asc`.
- **Knock-Out Counterfactual (`adif/evaluation/shuffle_counterfactual.py`)**: Permutes sample pairings across interacting regions while keeping every region's marginal trajectories and per-point L2/variance 100% unchanged.

## Quick Verification (Standalone GPU/CPU Test Suite)

```bash
python tests/test_adif_all.py
```

See [CODEX_HANDOFF.md](./CODEX_HANDOFF.md) for the complete 7×H200 data download, manifest reconciliation, and E0–E5 execution runbook.
