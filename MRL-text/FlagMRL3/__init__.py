"""FlagMRL-3: Alignment-Uniformity Spherical Distortion on Orthogonal Flag Bases."""

from FlagMRL3.flagmrl_3 import (
    FlagMRL3Basis,
    compute_u_lr,
    orthogonal_distance,
    orthogonality_error,
    polar_retraction,
    resolve_dims,
)
from FlagMRL3.model import FlagMRL3TextModel, pool_hidden

__all__ = [
    "FlagMRL3Basis",
    "FlagMRL3TextModel",
    "compute_u_lr",
    "orthogonal_distance",
    "orthogonality_error",
    "polar_retraction",
    "pool_hidden",
    "resolve_dims",
]
