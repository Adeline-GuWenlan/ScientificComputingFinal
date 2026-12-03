"""muon_ns: Newton--Schulz orthogonalization as used in the Muon optimizer.

Submodules
----------
iterations : cubic / quintic Newton--Schulz iterations and their scalar maps.
matrices   : test matrices with prescribed singular values.
metrics    : SVD reference polar factor and error measures.
timing     : median wall-clock timing helper.
plotting   : shared Matplotlib style and vector-PDF export.
config     : seeds, output paths, and experiment parameters.
"""

from .iterations import (
    CUBIC_COEFFS,
    MUON_QUINTIC_COEFFS,
    METHODS,
    get_coeffs,
    scalar_map,
    scalar_map_iterates,
    newton_schulz,
    newton_schulz_iterates,
)
from .matrices import random_orthonormal, singular_value_profile, make_test_matrix
from .metrics import (
    polar_factor_svd,
    polar_error,
    orthogonality_defect,
    singular_values,
)

__all__ = [
    "CUBIC_COEFFS",
    "MUON_QUINTIC_COEFFS",
    "METHODS",
    "get_coeffs",
    "scalar_map",
    "scalar_map_iterates",
    "newton_schulz",
    "newton_schulz_iterates",
    "random_orthonormal",
    "singular_value_profile",
    "make_test_matrix",
    "polar_factor_svd",
    "polar_error",
    "orthogonality_defect",
    "singular_values",
]
