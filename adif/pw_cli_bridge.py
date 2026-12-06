"""
Zero-Friction CLI & Path Bridge between ADiF and NVlabs/PointWorld.
Splits ADiF CLI arguments cleanly before invoking PointWorld's `arguments.parse_args()`,
so NOT A SINGLE LINE of `NVlabs/PointWorld` needs to be modified!
"""

from argparse import ArgumentParser
import os
import sys
from typing import Tuple

from adif.config import ADiFConfig, add_adif_args, build_adif_config_from_args


def parse_pw_and_adif_args() -> Tuple[object, ADiFConfig]:
    pre_parser = ArgumentParser(add_help=False)
    add_adif_args(pre_parser)
    adif_ns, pw_remaining_argv = pre_parser.parse_known_args(sys.argv[1:])
    adif_cfg = build_adif_config_from_args(adif_ns)

    pw_root = os.path.abspath(adif_cfg.pointworld_root)
    if not os.path.isdir(pw_root):
        raise FileNotFoundError(
            f"PointWorld root directory not found at '{pw_root}'. "
            "Pass --pointworld_root /path/to/PointWorld."
        )
    if pw_root not in sys.path:
        sys.path.insert(0, pw_root)

    from arguments import parse_args as pw_parse_args

    orig_argv = list(sys.argv)
    try:
        sys.argv = [orig_argv[0]] + pw_remaining_argv
        pw_args = pw_parse_args()
    finally:
        sys.argv = orig_argv

    for k, v in vars(adif_ns).items():
        setattr(pw_args, k, v)

    return pw_args, adif_cfg
