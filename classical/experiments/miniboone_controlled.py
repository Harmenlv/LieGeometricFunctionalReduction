"""Held-out controlled MiniBooNE experiment for sensitivity subspaces.

The calibration split constructs the projection.  Validation is used only for
training/early stopping.  Functional error and test residual energy are measured
on a disjoint held-out sample.  Every direction-level record is written before
aggregation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sensitivity_subspace import (
    empirical_output_jacobian,
    flatten_parameters,
    functional_rmse,
    model_outputs,
    path_length,
    project_update,
)


@dataclass
class Protocol:
    protocol_version: str
    data_path: str
    result_dir: str
    seeds: list[int]
    split_seed: int
    hidden_dim: int
    epochs: int
    patience: int
    batch_size: int
    learning_rate: float
    calibration_size: int
    test_measure_size: int
    n_directions: int
    k_values: list[int]
    delta_norm: float
    path_enabled: bool
    path_scales: list[float]
    path_steps: int
    path_measure_size: int
    path_directions_per_seed: int
    path_seed_limit: int | None = None


class MiniBooNENet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_protocol(path: Path) -> Protocol:
    with path.open("r", encoding="utf-8") as stream:
        return Protocol(**json.load(stream))


def load_raw_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        counts = stream.readline().split()
    n_signal, n_background = int(float(counts[0])), int(float(counts[1]))
    features = np.loadtxt(path, skiprows=1, dtype=np.float32)
    if features.shape[0] != n_signal + n_background:
        raise ValueError("MiniBooNE row count does not match the header")
    labels = np.zeros(features.shape[0], dtype=np.float32)
    labels[:n_signal] = 1.0
    return features, labels


def split_and_scale(
    features: np.ndarray, labels: np.ndarray, split_seed: int
) -> dict[str, tuple[Tensor, Tensor]]:
    # Fixed 70/10/10/10 train/calibration/validation/test split for every model seed.
    x_train, x_rest, y_train, y_rest = train_test_split(
        features, labels, test_size=0.30, random_state=split_seed, stratify=labels
    )
    x_cal, x_other, y_cal, y_other = train_test_split(
        x_rest, y_rest, test_size=2.0 / 3.0, random_state=split_seed + 1, stratify=y_rest
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_other, y_other, test_size=0.50, random_state=split_seed + 2, stratify=y_other
    )
    scaler = StandardScaler().fit(x_train)

    def convert(x: np.ndarray, y: np.ndarray) -> tuple[Tensor, Tensor]:
        xt = torch.from_numpy(scaler.transform(x).astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
        return xt, yt

    return {
        "train": convert(x_train, y_train),
        "calibration": convert(x_cal, y_cal),
        "validation": convert(x_val, y_val),
        "test": convert(x_test, y_test),
    }


def deterministic_subset(inputs: Tensor, size: int, seed: int) -> Tensor:
    if size > inputs.shape[0]:
        raise ValueError(f"requested {size} rows from a split containing {inputs.shape[0]}")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(inputs.shape[0], generator=generator)[:size]
    return inputs[indices]


def binary_loss(model: nn.Module, inputs: Tensor, labels: Tensor, pos_weight: Tensor) -> Tensor:
    return nn.functional.binary_cross_entropy_with_logits(
        model(inputs), labels, pos_weight=pos_weight
    )


@torch.no_grad()
def accuracy_from_theta(model: nn.Module, theta: Tensor, inputs: Tensor, labels: Tensor) -> float:
    logits = model_outputs(model, theta, inputs)
    predictions = (torch.sigmoid(logits) >= 0.5).to(labels.dtype)
    return float((predictions == labels).float().mean())


def train_model(
    model: nn.Module,
    splits: dict[str, tuple[Tensor, Tensor]],
    protocol: Protocol,
    seed: int,
) -> tuple[Tensor, dict[str, float]]:
    x_train, y_train = splits["train"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]
    positives = y_train.sum()
    pos_weight = ((y_train.numel() - positives) / positives.clamp_min(1.0)).reshape(1)
    loader_generator = torch.Generator().manual_seed(seed + 10_000)
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=protocol.batch_size,
        shuffle=True, generator=loader_generator
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=protocol.learning_rate)
    best_loss = math.inf
    best_theta = flatten_parameters(model)
    stale_epochs = 0
    started = time.perf_counter()

    for epoch in range(protocol.epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = binary_loss(model, xb, yb, pos_weight)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(binary_loss(model, x_val, y_val, pos_weight))
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_theta = flatten_parameters(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= protocol.patience:
                break

    theta = best_theta
    metrics = {
        "epochs_run": epoch + 1,
        "best_validation_bce": best_loss,
        "base_test_accuracy": accuracy_from_theta(model, theta, x_test, y_test),
        "training_seconds": time.perf_counter() - started,
    }
    return theta, metrics


def svd_sensitivity_basis(jacobian: Tensor) -> tuple[Tensor, Tensor]:
    # J = U S V^T; eigenvalues of J^T J / N are S^2 / N.
    _, singular_values, vh = torch.linalg.svd(jacobian, full_matrices=False)
    return vh.T, singular_values.square() / jacobian.shape[0]


def parameter_slices(model: nn.Module) -> list[tuple[str, slice]]:
    groups: list[tuple[str, slice]] = []
    offset = 0
    for name, parameter in model.named_parameters():
        groups.append((name, slice(offset, offset + parameter.numel())))
        offset += parameter.numel()
    return groups


def structured_basis(jacobian: Tensor, model: nn.Module) -> tuple[Tensor, Tensor]:
    """Best basis in the named-parameter block family, ranked across blocks."""
    candidates: list[tuple[float, Tensor]] = []
    parameter_count = jacobian.shape[1]
    for _, block in parameter_slices(model):
        block_jacobian = jacobian[:, block]
        _, singular_values, vh = torch.linalg.svd(block_jacobian, full_matrices=False)
        for local_index, singular_value in enumerate(singular_values):
            vector = torch.zeros(parameter_count, dtype=jacobian.dtype)
            vector[block] = vh[local_index]
            eigenvalue = float(singular_value.square() / jacobian.shape[0])
            candidates.append((eigenvalue, vector))
    candidates.sort(key=lambda item: item[0], reverse=True)
    values = torch.tensor([item[0] for item in candidates], dtype=jacobian.dtype)
    basis = torch.stack([item[1] for item in candidates], dim=1)
    return basis, values


def coordinate_projection(delta: Tensor, diagonal: Tensor, k: int) -> Tensor:
    indices = torch.topk(diagonal, k=k).indices
    projected = torch.zeros_like(delta)
    projected[indices] = delta[indices]
    return projected


def random_projection(delta: Tensor, k: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(delta.numel(), k, generator=generator, dtype=delta.dtype)
    basis, _ = torch.linalg.qr(gaussian, mode="reduced")
    return project_update(delta, basis)


def jacobian_energy(jacobian: Tensor, residual: Tensor) -> float:
    return float((jacobian @ residual).square().sum() / jacobian.shape[0])


def append_rows(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def run_seed(
    seed: int,
    splits: dict[str, tuple[Tensor, Tensor]],
    protocol: Protocol,
    result_dir: Path,
) -> tuple[list[dict], list[dict], dict]:
    set_seed(seed)
    input_dim = splits["train"][0].shape[1]
    model = MiniBooNENet(input_dim, protocol.hidden_dim)
    theta0, training_metrics = train_model(model, splits, protocol, seed)

    x_cal = deterministic_subset(splits["calibration"][0], protocol.calibration_size, 40_000 + seed)
    x_test_measure = deterministic_subset(splits["test"][0], protocol.test_measure_size, 50_000 + seed)
    y_test_measure = deterministic_subset(splits["test"][1], protocol.test_measure_size, 50_000 + seed)

    basis_started = time.perf_counter()
    j_cal = empirical_output_jacobian(model, theta0, x_cal)
    spectral_vectors, eigenvalues = svd_sensitivity_basis(j_cal)
    layer_vectors, layer_values = structured_basis(j_cal, model)
    basis_seconds = time.perf_counter() - basis_started
    j_test = empirical_output_jacobian(model, theta0, x_test_measure)
    diagonal = j_cal.square().mean(dim=0)

    total_energy = float(eigenvalues.sum())
    cumulative = torch.cumsum(eigenvalues, dim=0) / eigenvalues.sum().clamp_min(1e-12)
    effective_rank = float(eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(1e-12))
    seed_summary = {
        "seed": seed,
        **training_metrics,
        "parameter_count": theta0.numel(),
        "calibration_size": x_cal.shape[0],
        "test_measure_size": x_test_measure.shape[0],
        "basis_seconds": basis_seconds,
        "total_calibration_sensitivity": total_energy,
        "effective_rank": effective_rank,
        **{f"rho_{k}": float(cumulative[min(k, cumulative.numel()) - 1]) for k in protocol.k_values},
    }

    main_rows: list[dict] = []
    methods = ("Spectral", "Layer-Structured", "Coordinate", "Random")
    x_test_full, y_test_full = splits["test"]
    for direction_id in range(protocol.n_directions):
        generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
        delta = torch.randn(theta0.numel(), generator=generator)
        delta = delta / delta.norm().clamp_min(1e-12) * protocol.delta_norm
        theta_full = theta0 + delta
        full_accuracy = accuracy_from_theta(model, theta_full, x_test_full, y_test_full)
        for k in protocol.k_values:
            projections = OrderedDict(
                Spectral=project_update(delta, spectral_vectors[:, :k]),
                **{
                    "Layer-Structured": project_update(delta, layer_vectors[:, :k]),
                    "Coordinate": coordinate_projection(delta, diagonal, k),
                    "Random": random_projection(delta, k, 900_000 * seed + 1_000 * direction_id + k),
                },
            )
            for method in methods:
                projected = projections[method]
                residual = delta - projected
                theta_projected = theta0 + projected
                main_rows.append({
                    "protocol_version": protocol.protocol_version,
                    "seed": seed,
                    "direction_id": direction_id,
                    "k": k,
                    "method": method,
                    "delta_norm": protocol.delta_norm,
                    "calibration_residual_energy": jacobian_energy(j_cal, residual),
                    "test_residual_energy": jacobian_energy(j_test, residual),
                    "test_functional_rmse": float(functional_rmse(model, theta_full, theta_projected, x_test_measure)),
                    "full_update_test_accuracy": full_accuracy,
                    "projected_update_test_accuracy": accuracy_from_theta(model, theta_projected, x_test_full, y_test_full),
                })

    path_rows: list[dict] = []
    path_seed_limit = protocol.path_seed_limit or len(protocol.seeds)
    if protocol.path_enabled and protocol.seeds.index(seed) < path_seed_limit:
        x_path = deterministic_subset(splits["test"][0], protocol.path_measure_size, 60_000 + seed)
        j_path_base = empirical_output_jacobian(model, theta0, x_path)
        for direction_id in range(protocol.path_directions_per_seed):
            generator = torch.Generator().manual_seed(700_000 * seed + direction_id)
            unit = torch.randn(theta0.numel(), generator=generator)
            unit = unit / unit.norm().clamp_min(1e-12)
            k = min(5, spectral_vectors.shape[1])
            for scale in protocol.path_scales:
                delta = unit * scale
                projected = project_update(delta, spectral_vectors[:, :k])
                theta_full = theta0 + delta
                theta_projected = theta0 + projected
                residual = delta - projected
                path_rows.append({
                    "protocol_version": protocol.protocol_version,
                    "seed": seed,
                    "direction_id": direction_id,
                    "k": k,
                    "scale": scale,
                    "base_linear_error": math.sqrt(max(jacobian_energy(j_path_base, residual), 0.0)),
                    "held_out_functional_rmse": float(functional_rmse(model, theta_full, theta_projected, x_path)),
                    "held_out_path_length": float(path_length(model, theta_projected, theta_full, x_path, protocol.path_steps)),
                    "path_steps": protocol.path_steps,
                    "path_measure_size": protocol.path_measure_size,
                })
    return main_rows, path_rows, seed_summary


def summarize_and_plot(
    main_rows: list[dict], summaries: list[dict], result_dir: Path,
    figure_prefix: str = "miniboone",
) -> None:
    summary_fields = sorted({key for row in summaries for key in row})
    with (result_dir / "seed_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)

    methods = ["Spectral", "Layer-Structured", "Coordinate", "Random"]
    display_labels = {
        "Spectral": "Spectral",
        "Layer-Structured": "Lie-Structured",
        "Coordinate": "Coordinate",
        "Random": "Random",
    }
    k_values = sorted({int(row["k"]) for row in main_rows})
    aggregate_rows: list[dict] = []
    for method in methods:
        for k in k_values:
            selected = [row for row in main_rows if row["method"] == method and int(row["k"]) == k]
            for metric in ("calibration_residual_energy", "test_residual_energy", "test_functional_rmse"):
                per_seed = []
                for seed in sorted({int(row["seed"]) for row in selected}):
                    values = [float(row[metric]) for row in selected if int(row["seed"]) == seed]
                    per_seed.append(float(np.mean(values)))
                aggregate_rows.append({
                    "method": method, "k": k, "metric": metric,
                    "mean_over_seeds": float(np.mean(per_seed)),
                    "std_over_seeds": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                    "n_model_seeds": len(per_seed),
                })
    fields = list(aggregate_rows[0])
    with (result_dir / "aggregate_by_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for method in methods:
        for axis, metric, title in zip(
            axes,
            ("test_residual_energy", "test_functional_rmse"),
            ("Held-out residual energy", "Held-out functional RMSE"),
        ):
            means = [next(row["mean_over_seeds"] for row in aggregate_rows if row["method"] == method and row["k"] == k and row["metric"] == metric) for k in k_values]
            standard_deviations = [next(row["std_over_seeds"] for row in aggregate_rows if row["method"] == method and row["k"] == k and row["metric"] == metric) for k in k_values]
            axis.plot(k_values, means, marker="o", label=display_labels[method])
            lower = np.asarray(means) - np.asarray(standard_deviations)
            upper = np.asarray(means) + np.asarray(standard_deviations)
            axis.fill_between(k_values, lower, upper, alpha=0.12)
            axis.set_title(title)
            axis.set_xlabel("Projection dimension k")
            axis.grid(alpha=0.3)
    axes[0].set_ylabel("Error")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(result_dir / f"{figure_prefix}_heldout_main.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / f"{figure_prefix}_heldout_main.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.config)
    result_dir = Path(protocol.result_dir)
    if not result_dir.is_absolute():
        result_dir = Path(__file__).resolve().parents[1] / result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(protocol.__dict__, stream, indent=2)

    features, labels = load_raw_dataset(Path(protocol.data_path))
    splits = split_and_scale(features, labels, protocol.split_seed)
    split_counts = {name: int(values[0].shape[0]) for name, values in splits.items()}
    print(f"split_counts={split_counts}")

    all_main_rows: list[dict] = []
    all_path_rows: list[dict] = []
    summaries: list[dict] = []
    main_csv = result_dir / "direction_level_results.csv"
    path_csv = result_dir / "path_results.csv"
    if main_csv.exists() or path_csv.exists():
        raise FileExistsError(f"result directory already contains row-level output: {result_dir}")

    for seed in protocol.seeds:
        started = time.perf_counter()
        main_rows, path_rows, summary = run_seed(seed, splits, protocol, result_dir)
        append_rows(main_csv, list(main_rows[0]), main_rows)
        if path_rows:
            append_rows(path_csv, list(path_rows[0]), path_rows)
        all_main_rows.extend(main_rows)
        all_path_rows.extend(path_rows)
        summaries.append(summary)
        print(
            f"seed={seed} accuracy={summary['base_test_accuracy']:.4f} "
            f"effective_rank={summary['effective_rank']:.2f} "
            f"elapsed={time.perf_counter() - started:.1f}s"
        )

    summarize_and_plot(all_main_rows, summaries, result_dir)
    print(f"completed result_dir={result_dir}")


if __name__ == "__main__":
    main()
