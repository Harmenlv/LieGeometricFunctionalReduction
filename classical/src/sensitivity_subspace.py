"""Shared implementation for the sensitivity-subspace formulation.

The routines deliberately operate on flattened parameter updates while preserving
all model outputs in the empirical Jacobian.  They are intended for exact,
small-model validation.  Large-model experiments should replace the explicit
Jacobian/covariance with matrix-free or randomized SVD routines.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.func import functional_call, jacrev, vmap


def _parameter_spec(model: nn.Module) -> tuple[list[str], list[torch.Size], list[int]]:
    named = list(model.named_parameters())
    names = [name for name, _ in named]
    shapes = [parameter.shape for _, parameter in named]
    sizes = [parameter.numel() for _, parameter in named]
    return names, shapes, sizes


def flatten_parameters(model: nn.Module) -> Tensor:
    """Return a detached flat copy of all trainable parameters."""
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


def vector_to_parameter_dict(model: nn.Module, theta: Tensor) -> OrderedDict[str, Tensor]:
    """Create a differentiable parameter mapping for ``functional_call``."""
    names, shapes, sizes = _parameter_spec(model)
    if theta.numel() != sum(sizes):
        raise ValueError(f"theta has {theta.numel()} entries; expected {sum(sizes)}")
    pieces = torch.split(theta, sizes)
    return OrderedDict((name, piece.reshape(shape)) for name, shape, piece in zip(names, shapes, pieces))


def model_outputs(model: nn.Module, theta: Tensor, inputs: Tensor) -> Tensor:
    """Evaluate a model at a flat parameter vector without mutating the module."""
    params = vector_to_parameter_dict(model, theta)
    outputs = functional_call(model, params, (inputs,))
    if outputs.ndim == 1:
        outputs = outputs.unsqueeze(-1)
    return outputs


def empirical_output_jacobian(model: nn.Module, theta: Tensor, inputs: Tensor) -> Tensor:
    """Return the complete empirical output Jacobian.

    The returned matrix has shape ``[N * M, P]``, where ``M`` is the number of
    outputs per sample.  Thus binary, regression, and multi-class models share
    the same definition of ``C = J.T @ J / N``.
    """
    if inputs.ndim < 2:
        raise ValueError("inputs must include a batch dimension")

    def one_sample_output(flat_theta: Tensor, sample: Tensor) -> Tensor:
        out = model_outputs(model, flat_theta, sample.unsqueeze(0))
        return out.reshape(-1)

    per_sample = vmap(jacrev(one_sample_output), in_dims=(None, 0))(theta, inputs)
    return per_sample.reshape(-1, theta.numel())


def empirical_sensitivity_covariance(model: nn.Module, theta: Tensor, calibration_inputs: Tensor) -> Tensor:
    """Compute ``C_hat = (1/N) sum_x J_x.T J_x`` on calibration data."""
    jacobian = empirical_output_jacobian(model, theta, calibration_inputs)
    covariance = jacobian.T @ jacobian / calibration_inputs.shape[0]
    return 0.5 * (covariance + covariance.T)


def functional_rmse(model: nn.Module, theta_a: Tensor, theta_b: Tensor, test_inputs: Tensor) -> Tensor:
    """Empirical L2 discrepancy using an evaluation set independent of calibration."""
    outputs_a = model_outputs(model, theta_a, test_inputs)
    outputs_b = model_outputs(model, theta_b, test_inputs)
    per_sample_squared_norm = (outputs_a - outputs_b).square().reshape(outputs_a.shape[0], -1).sum(dim=1)
    return torch.sqrt(torch.mean(per_sample_squared_norm))


@dataclass(frozen=True)
class SpectralDiagnostics:
    eigenvalues: Tensor
    cumulative_energy: Tensor
    effective_rank: Tensor


def spectral_basis(covariance: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Return leading eigenvectors and nonnegative eigenvalues in descending order."""
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    if not 0 < k <= covariance.shape[0]:
        raise ValueError("k must satisfy 0 < k <= parameter dimension")
    values, vectors = torch.linalg.eigh(0.5 * (covariance + covariance.T))
    order = torch.argsort(values, descending=True)
    values = torch.clamp(values[order], min=0.0)
    vectors = vectors[:, order]
    return vectors[:, :k], values


def spectral_diagnostics(covariance: Tensor) -> SpectralDiagnostics:
    """Compute cumulative energy and participation-ratio effective rank."""
    _, values = spectral_basis(covariance, covariance.shape[0])
    total = values.sum()
    if total <= 0:
        cumulative = torch.zeros_like(values)
        effective_rank = torch.zeros((), dtype=values.dtype, device=values.device)
    else:
        cumulative = torch.cumsum(values, dim=0) / total
        effective_rank = total.square() / torch.clamp(values.square().sum(), min=torch.finfo(values.dtype).eps)
    return SpectralDiagnostics(values, cumulative, effective_rank)


def project_update(delta: Tensor, basis: Tensor) -> Tensor:
    """Orthogonally project an update onto columns of an orthonormal basis."""
    if basis.ndim != 2 or basis.shape[0] != delta.numel():
        raise ValueError("basis must have shape [delta.numel(), k]")
    return basis @ (basis.T @ delta)


def residual_energy(delta: Tensor, projected_delta: Tensor, covariance: Tensor) -> Tensor:
    residual = delta - projected_delta
    return residual @ covariance @ residual


def path_length(
    model: nn.Module,
    theta_start: Tensor,
    theta_end: Tensor,
    calibration_inputs: Tensor,
    steps: int = 11,
) -> Tensor:
    """Trapezoidal straight-path sensitivity length.

    The same calibration sample is used at all quadrature points.  The returned
    quantity upper-bounds functional discrepancy on that empirical measure up to
    numerical integration error; it is not an optimized geodesic.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2")
    velocity = theta_end - theta_start
    ts = torch.linspace(0.0, 1.0, steps, dtype=theta_start.dtype, device=theta_start.device)
    values = []
    for t in ts:
        theta_t = theta_start + t * velocity
        # Compute v^T(J^T J/N)v as ||Jv||^2/N without materializing P x P C.
        jacobian_t = empirical_output_jacobian(model, theta_t, calibration_inputs)
        tangent_output = jacobian_t @ velocity
        quadratic = torch.clamp(
            tangent_output.square().sum() / calibration_inputs.shape[0], min=0.0
        )
        values.append(torch.sqrt(quadratic))
    return torch.trapezoid(torch.stack(values), ts)


def choose_rank_by_tail_energy(eigenvalues: Tensor, tolerance: float) -> int:
    """Choose the smallest k whose relative discarded energy is at most tolerance."""
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("tolerance must lie in [0, 1)")
    values = torch.clamp(eigenvalues, min=0.0)
    total = values.sum()
    if total <= 0:
        return 1
    retained = torch.cumsum(values, dim=0) / total
    threshold = 1.0 - tolerance
    return int(torch.nonzero(retained >= threshold, as_tuple=False)[0, 0].item() + 1)
