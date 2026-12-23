"""Core utilities for sensitivity-subspace update compression."""

from .sensitivity_subspace import (
    empirical_output_jacobian,
    empirical_sensitivity_covariance,
    functional_rmse,
    path_length,
    spectral_basis,
    spectral_diagnostics,
    project_update,
)

__all__ = [
    "empirical_output_jacobian",
    "empirical_sensitivity_covariance",
    "functional_rmse",
    "path_length",
    "spectral_basis",
    "spectral_diagnostics",
    "project_update",
]
