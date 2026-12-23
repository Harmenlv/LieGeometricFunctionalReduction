import pathlib
import sys

import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sensitivity_subspace import (  # noqa: E402
    empirical_sensitivity_covariance,
    flatten_parameters,
    functional_rmse,
    path_length,
    project_update,
    spectral_basis,
)


class LinearMultiOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        return self.linear(x)


def test_multi_output_covariance_is_psd_and_uses_all_outputs():
    model = LinearMultiOutput().double()
    theta = flatten_parameters(model).double().requires_grad_(True)
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], dtype=torch.float64)
    covariance = empirical_sensitivity_covariance(model, theta, x)
    assert covariance.shape == (4, 4)
    assert torch.linalg.eigvalsh(covariance).min() >= -1e-12
    assert torch.count_nonzero(torch.diag(covariance)) == 4


def test_spectral_basis_minimizes_monte_carlo_isotropic_residual_energy():
    covariance = torch.diag(torch.tensor([5.0, 2.0, 0.5], dtype=torch.float64))
    basis, _ = spectral_basis(covariance, k=1)
    generator = torch.Generator().manual_seed(7)
    deltas = torch.randn(20000, 3, generator=generator, dtype=torch.float64)
    spectral_residuals = deltas - (deltas @ basis) @ basis.T
    random_basis = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float64)
    random_basis = random_basis / random_basis.norm()
    random_residuals = deltas - (deltas @ random_basis) @ random_basis.T
    spectral_risk = torch.mean(torch.einsum("ni,ij,nj->n", spectral_residuals, covariance, spectral_residuals))
    random_risk = torch.mean(torch.einsum("ni,ij,nj->n", random_residuals, covariance, random_residuals))
    assert spectral_risk < random_risk


def test_path_length_matches_functional_error_for_linear_model():
    model = LinearMultiOutput().double()
    theta_start = flatten_parameters(model).double().requires_grad_(True)
    theta_end = (theta_start.detach() + torch.tensor([0.1, -0.2, 0.05, 0.3], dtype=torch.float64)).requires_grad_(True)
    x = torch.tensor([[1.0, 0.5], [-0.5, 2.0], [1.5, -1.0]], dtype=torch.float64)
    error = functional_rmse(model, theta_start, theta_end, x)
    length = path_length(model, theta_start, theta_end, x, steps=3)
    assert torch.allclose(length, error, atol=1e-10, rtol=1e-10)
