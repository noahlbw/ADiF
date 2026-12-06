"""
Configuration and CLI extensions for ADiF experiments (E0 -> E5) and all baselines.
"""

from dataclasses import dataclass, asdict
from argparse import ArgumentParser
from typing import Any, Dict, Optional


VALID_STAGES = (
    "e0_frozen_pw",      # Pure frozen PointWorld baseline reproduction & residual diagnosis
    "e1_deterministic",  # Train deterministic refinement head only (PointWorld loss + regularizers)
    "e2_e3_stochastic",  # Freeze backbone + deterministic head; train 256D stochastic head ONLY
    "e4_joint",          # Jointly fine-tune deterministic + stochastic heads (+ optional last PTv3 stage)
)

VALID_DET_VARIANTS = (
    "none",              # Use raw frozen PointWorld center trajectory mu_PW directly
    "residual_mlp",      # G1 Baseline: Parameter-matched (~1.8M) pointwise + robot-distance residual MLP
    "se3_grouping",      # G1 Baseline: Softmax mutually-exclusive rigid SE(3) grouping (SE3-Nets style)
    "slot_static",       # G1 Baseline: Action-agnostic Slot-Attention static factor decomposition
    "odf_no_graph",      # Ablation: Overlapping Dynamical Factors without interaction graph
    "odf_prefix",        # Single-pass deterministic factors conditioned on robot actions through each time
    "odf_static_graph",  # Ablation: Overlapping Dynamical Factors + t=0 static geometry graph (no robot gate)
    "odf_random_graph",  # Ablation: Overlapping Dynamical Factors + random fixed candidate edges
    "adif_det",          # Ours (E1): Action-Aware ODF (Sigmoid) + Trajectory-Swept Action-Gated Graph (TAG-Graph)
)

VALID_STOCH_VARIANTS = (
    "none",                    # Deterministic prediction only
    "heteroscedastic_point",   # G2 Baseline: Learned per-point, per-step 3D independent Gaussian (rho = 0)
    "global_latent",           # G2 Baseline: 256D global latent + cross-attention factor modulation
    "low_rank",                # G2 Baseline: Unconstrained rank-256 conditional Gaussian over factors
    "node_stochastic",         # G2 Baseline: 32 nodes x 8D (256D) independent node latents + TAG-Graph propagation
    "directed_edge_indep",     # Ablation: 64 edges with independent j->k and k->j noise (256D total, breaks sharing)
    "ce_asc_resampled",        # Ablation: Shared undirected edge z_{e,t} resampled independently at every timestep
    "ce_asc",                  # Ours (E3/Full): Persistent shared undirected edge z_e (64 x 4D = 256D) with exact E[Y]=mu
)


@dataclass
class ADiFConfig:
    # Experiment stage & model variants
    stage: str = "e1_deterministic"
    det_variant: str = "adif_det"
    stoch_variant: str = "none"

    # Backbone control
    pointworld_root: str = "../PointWorld"
    unfreeze_last_ptv3_dec: bool = False
    det_head_ckpt: Optional[str] = None
    adif_ckpt: Optional[str] = None

    # Innovation 1: Action-Aware Overlapping Dynamical Factorization (ODF)
    num_factors: int = 32
    factor_dim: int = 160
    assign_top_m: int = 4
    assign_mode: str = "sigmoid"       # 'sigmoid' (overlapping, default) or 'softmax' (ablation)
    fps_motion_boost: float = 2.0
    use_bg_retention_gate: bool = True

    # Innovation 2: Trajectory-Swept Action-Gated Interaction Graph (TAG-Graph)
    num_edges: int = 64
    max_node_degree: int = 6
    hidden_dim: int = 384              # Matched so ALL G1/G2 models have ~1.40M trainable params!

    # Innovation 3: Covariance-Explicit Action-Induced Stochastic Coupling (CE-ASC)
    edge_z_dim: int = 4                # 64 * 4 = 256 total stochastic degrees of freedom
    total_z_budget: int = 256          # Enforced across node_stochastic (32x8), global_latent (256), low_rank (256)
    init_stoch_std_m: float = 0.004    # Initial residual std in meters (~4mm) for smooth early ES gradients
    num_train_samples: int = 16        # H200 144GB easily supports S=16..32 in parallel
    num_eval_samples: int = 32

    # Losses & Proper Scoring Rules
    lambda_sparse: float = 1e-3
    lambda_cover: float = 2e-3
    lambda_edge: float = 1e-3
    lambda_anticollapse: float = 1e-3
    lambda_es: float = 1.0
    lambda_vs: float = 2.0
    lambda_prob_in_e4: float = 0.5
    es_w_min: float = 0.05
    es_tau_meters: float = 0.05
    vs_p_order: float = 0.5
    vs_num_pairs: int = 512

    def validate(self) -> None:
        if self.stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{self.stage}'. Must be one of {VALID_STAGES}")
        if self.det_variant not in VALID_DET_VARIANTS:
            raise ValueError(f"Invalid det_variant '{self.det_variant}'. Must be one of {VALID_DET_VARIANTS}")
        if self.det_variant == "odf_prefix" and (self.stage != "e1_deterministic" or self.stoch_variant != "none"):
            raise ValueError("odf_prefix predicts deterministic action-conditioned trajectories in E1")
        if self.stoch_variant not in VALID_STOCH_VARIANTS:
            raise ValueError(f"Invalid stoch_variant '{self.stoch_variant}'. Must be one of {VALID_STOCH_VARIANTS}")
        if self.assign_mode not in ("sigmoid", "softmax"):
            raise ValueError(f"assign_mode must be 'sigmoid' or 'softmax', got {self.assign_mode}")
        if self.num_edges * self.edge_z_dim != self.total_z_budget:
            raise ValueError(
                f"Fairness violation: num_edges ({self.num_edges}) * edge_z_dim ({self.edge_z_dim}) "
                f"must equal total_z_budget ({self.total_z_budget})."
            )
        if self.total_z_budget % self.num_factors != 0:
            raise ValueError(
                f"total_z_budget ({self.total_z_budget}) must be divisible by num_factors ({self.num_factors}) "
                "so node_stochastic matches exact latent dimensionality."
            )
        if self.stage in ("e2_e3_stochastic", "e4_joint") and self.stoch_variant == "none":
            raise ValueError(f"Stage '{self.stage}' requires stoch_variant != 'none'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _str2bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise ValueError(f"Cannot parse boolean value from {v!r}")


def _opt_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return None if s == "" or s.lower() == "none" else s


def add_adif_args(parser: ArgumentParser) -> ArgumentParser:
    group = parser.add_argument_group("ADiF Configuration")
    group.add_argument("--adif_stage", type=str, default="e1_deterministic", choices=VALID_STAGES)
    group.add_argument("--det_variant", type=str, default="adif_det", choices=VALID_DET_VARIANTS)
    group.add_argument("--stoch_variant", type=str, default="none", choices=VALID_STOCH_VARIANTS)
    group.add_argument("--pointworld_root", type=str, default="../PointWorld")
    group.add_argument("--unfreeze_last_ptv3_dec", type=_str2bool, default=False)
    group.add_argument("--det_head_ckpt", type=_opt_str, default=None)
    group.add_argument("--adif_ckpt", type=_opt_str, default=None)

    group.add_argument("--num_factors", type=int, default=32)
    group.add_argument("--factor_dim", type=int, default=160)
    group.add_argument("--assign_top_m", type=int, default=4)
    group.add_argument("--assign_mode", type=str, default="sigmoid", choices=["sigmoid", "softmax"])
    group.add_argument("--fps_motion_boost", type=float, default=2.0)
    group.add_argument("--use_bg_retention_gate", type=_str2bool, default=True)

    group.add_argument("--num_edges", type=int, default=64)
    group.add_argument("--max_node_degree", type=int, default=6)
    group.add_argument("--adif_hidden_dim", type=int, default=384)

    group.add_argument("--edge_z_dim", type=int, default=4)
    group.add_argument("--total_z_budget", type=int, default=256)
    group.add_argument("--init_stoch_std_m", type=float, default=0.004)
    group.add_argument("--num_train_samples", type=int, default=16)
    group.add_argument("--num_eval_samples", type=int, default=32)

    group.add_argument("--lambda_sparse", type=float, default=1e-3)
    group.add_argument("--lambda_cover", type=float, default=2e-3)
    group.add_argument("--lambda_edge", type=float, default=1e-3)
    group.add_argument("--lambda_anticollapse", type=float, default=1e-3)
    group.add_argument("--lambda_es", type=float, default=1.0)
    group.add_argument("--lambda_vs", type=float, default=2.0)
    group.add_argument("--lambda_prob_in_e4", type=float, default=0.5)
    group.add_argument("--es_w_min", type=float, default=0.05)
    group.add_argument("--es_tau_meters", type=float, default=0.05)
    group.add_argument("--vs_p_order", type=float, default=0.5)
    group.add_argument("--vs_num_pairs", type=int, default=512)
    return parser


def build_adif_config_from_args(args: Any) -> ADiFConfig:
    cfg = ADiFConfig(
        stage=getattr(args, "adif_stage", "e1_deterministic"),
        det_variant=getattr(args, "det_variant", "adif_det"),
        stoch_variant=getattr(args, "stoch_variant", "none"),
        pointworld_root=getattr(args, "pointworld_root", "../PointWorld"),
        unfreeze_last_ptv3_dec=bool(getattr(args, "unfreeze_last_ptv3_dec", False)),
        det_head_ckpt=getattr(args, "det_head_ckpt", None),
        adif_ckpt=getattr(args, "adif_ckpt", None),
        num_factors=int(getattr(args, "num_factors", 32)),
        factor_dim=int(getattr(args, "factor_dim", 160)),
        assign_top_m=int(getattr(args, "assign_top_m", 4)),
        assign_mode=str(getattr(args, "assign_mode", "sigmoid")),
        fps_motion_boost=float(getattr(args, "fps_motion_boost", 2.0)),
        use_bg_retention_gate=bool(getattr(args, "use_bg_retention_gate", True)),
        num_edges=int(getattr(args, "num_edges", 64)),
        max_node_degree=int(getattr(args, "max_node_degree", 6)),
        hidden_dim=int(getattr(args, "adif_hidden_dim", 384)),
        edge_z_dim=int(getattr(args, "edge_z_dim", 4)),
        total_z_budget=int(getattr(args, "total_z_budget", 256)),
        init_stoch_std_m=float(getattr(args, "init_stoch_std_m", 0.004)),
        num_train_samples=int(getattr(args, "num_train_samples", 16)),
        num_eval_samples=int(getattr(args, "num_eval_samples", 32)),
        lambda_sparse=float(getattr(args, "lambda_sparse", 1e-3)),
        lambda_cover=float(getattr(args, "lambda_cover", 2e-3)),
        lambda_edge=float(getattr(args, "lambda_edge", 1e-3)),
        lambda_anticollapse=float(getattr(args, "lambda_anticollapse", 1e-3)),
        lambda_es=float(getattr(args, "lambda_es", 1.0)),
        lambda_vs=float(getattr(args, "lambda_vs", 2.0)),
        lambda_prob_in_e4=float(getattr(args, "lambda_prob_in_e4", 0.5)),
        es_w_min=float(getattr(args, "es_w_min", 0.05)),
        es_tau_meters=float(getattr(args, "es_tau_meters", 0.05)),
        vs_p_order=float(getattr(args, "vs_p_order", 0.5)),
        vs_num_pairs=int(getattr(args, "vs_num_pairs", 512)),
    )
    cfg.validate()
    return cfg
