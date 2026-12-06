"""
ADiF: Action-Conditioned Dynamical Factorization and Shared Interaction Uncertainty
for 3D Point-Flow World Models.
"""

from adif.config import ADiFConfig, add_adif_args, build_adif_config_from_args

__all__ = [
    "ADiFConfig",
    "add_adif_args",
    "build_adif_config_from_args",
]
