# ADiF / Lie-ADiF Empirical Results Summary

All raw evaluation JSONs are archived under [`results/eval_summaries/`](results/eval_summaries/) and [`results/e0_reports/`](results/e0_reports/).  
All experiments evaluate on top of official frozen `PointWorld-Large` (`large-droid+behavior/model-best.pt`, 1.288B params) with zero extra object/part supervision and strict parameter/latent-budget parity.

---

## 1. E0 Empirical Motivation (Frozen Official `PointWorld-Large`)

| Dataset | Clips | `Moving L2` (↓) | `Static L2` (↓) | Top-10% Hardest `Moving L2` | Adjacent Region Residual Corr (↑) | Distant Region Abs Corr |
|---|---:|---:|---:|---:|---:|---:|
| `BEHAVIOR t0` (1 task, official split) | 612 | `0.012200 m` | `0.001161 m` | `0.044727 m` (3.67×) | **`+0.7063`** (`abs=0.7548`) | `0.6531` |
| `BEHAVIOR Dev-8` (8 tasks, official split) | 2,000 | `0.009408 m` | `0.001049 m` | `0.032649 m` (3.47×) | **`+0.7834`** (`abs=0.8129`) | `0.6500` |

> **Key Finding**: Across 2,000 official Dev-8 test clips, adjacent interacting regions exhibit **`+0.7834` signed residual correlation**, directly motivating coupled contact-graph dynamics (`Lie-TAG`) and shared-edge tangent-space uncertainty (`Lie-CE-ASC`).

---

## 2. Deterministic Main Table — 8-Task `BEHAVIOR Dev-8` (2,000 Official Test Clips, Same-Script `eval_adif.py`)

| Method | Trainable Params (% of 1.288B) | `Moving L2` (↓) | Δ vs E0 | `Static L2` (↓) | Δ vs E0 | Latency / Clip |
|---|---:|---:|---:|---:|---:|---:|
| **E0: Official Frozen `PointWorld-Large`** | `0` | `0.008816 m` | — | `0.001057 m` | — | `43.2 ms` |
| `Last-Block Only (none)` (2.5k) | `0.79M` (0.06%) | `0.008473 m` | −3.89% | `0.000719 m` | −32.0% | `43.6 ms` |
| `Residual MLP` (2.5k) | `2.18M` (0.17%) | `0.009290 m` | +5.38% | `0.002676 m` | +153.2% | `44.9 ms` |
| `ODF Static Graph` (2.5k, affine) | `2.09M` (0.16%) | `0.008422 m` | −4.47% | `0.000708 m` | −33.0% | `47.9 ms` |
| `ADiF v1` (2.5k, 12-DoF affine) | `2.09M` (0.16%) | `0.008309 m` | −5.75% | `0.000713 m` | −32.5% | `46.7 ms` |
| `SE(3) Grouping` (4k, $H^1$ + Cosine) | `2.19M` (0.17%) | `0.008378 m` | −4.97% | `0.000584 m` | −44.7% | — |
| **`Lie-ADiF` (`odf_no_graph`, 4k, $H^1$ + Cosine)** | **`2.14M` (0.16%)** | **`0.008179 m`** | **−7.23%** | **`0.000626 m`** | **−40.8%** | **`46.6 ms` (+7.9%)** |

*(8k-step 6×H200 full `Lie-ADiF` multi-seed & `Lie-CE-ASC` suite currently running on GPU 0, 1, 2, 4, 5, 6 — will be appended upon completion.)*

---

## 3. Probabilistic Innovation Showdown (Equal 256D Latent Budget, `S=16`)

### 3A. `BEHAVIOR t0` (612 Official Test Clips, V3)
| Probabilistic Method (256D) | `ES weighted` (↓) | `ES unweighted` (↓) | `VS sparse` (↓) | `pairing_gain` (↑) | Latency |
|---|---:|---:|---:|---:|---:|
| **`CE-ASC` (Ours)** | **`0.004514`** | **`0.001902`** | `0.000181` | **`+0.000518`** | `99.3 ms` |
| `Heteroscedastic Point` | `0.004526` | `0.001910` | `0.000217` | `0.000000` | `101.0 ms` |
| `Conditional Low-Rank` | `0.004723` | `0.002000` | **`0.000165`** | `+0.000867` | `95.6 ms` |
| `Global Latent` | `0.004762` | `0.002034` | `0.000183` | `+0.001055` | `99.4 ms` |

### 3B. Synthetic 3-Body Coupled Tray–Box–Table Verification (`Lie-CE-ASC` 6D $\mathfrak{se}(3)$ Tangent Twist)
| Method | `Joint ES` (↓) | `Full VS` (↓) | `Tray-Box VS (intact)` (↓) | `VS (shuffled)` | `Pairing Gain` (↑) |
|---|---:|---:|---:|---:|---:|
| **`Lie-CE-ASC` (Ours)** | **`0.02489`** | **`0.000864`** | **`0.000125`** | `0.013518` (108×) | **`+0.013394`** |
| `Directed Edge Indep` | `0.02696` | `0.002084` | `0.006682` | `0.007443` | `+0.000761` |
| `Heteroscedastic Point` | `0.02825` | `0.001889` | `0.000165` | `0.000165` | `+0.000000` |
