"""Held-out C-MAPSS FD004 validation for sensitivity subspaces.

Engine identities, rather than individual rows, are split across training,
calibration, validation, and test partitions.  The sensitivity basis is built
only on calibration engines and every reported functional quantity is measured
on unseen test engines.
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

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.miniboone_controlled import (
    append_rows,
    coordinate_projection,
    deterministic_subset,
    jacobian_energy,
    random_projection,
    structured_basis,
    summarize_and_plot,
    svd_sensitivity_basis,
)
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
    data_dir: str
    result_dir: str
    subset: str
    seeds: list[int]
    split_seed: int
    hidden_dim: int
    epochs: int
    patience: int
    batch_size: int
    learning_rate: float
    rul_cap: float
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


class CMapssNet(nn.Module):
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


def locate_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {name} below {root}, found {len(matches)}")
    return matches[0]


def load_training_frame(data_dir: Path, subset: str, rul_cap: float) -> pd.DataFrame:
    path = locate_file(data_dir, f"train_{subset}.txt")
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    if raw.shape[1] < 26:
        raise ValueError(f"unexpected C-MAPSS column count: {raw.shape[1]}")
    columns = ["unit", "cycle", "op1", "op2", "op3"] + [f"sensor{i}" for i in range(1, 22)]
    raw = raw.iloc[:, : len(columns)].copy()
    raw.columns = columns
    maximum_cycle = raw.groupby("unit")["cycle"].transform("max")
    raw["rul"] = np.minimum((maximum_cycle - raw["cycle"]).to_numpy(), rul_cap)
    return raw


def split_engine_ids(engine_ids: np.ndarray, split_seed: int) -> dict[str, np.ndarray]:
    ids = np.asarray(sorted(engine_ids), dtype=np.int64)
    rng = np.random.default_rng(split_seed)
    ids = rng.permutation(ids)
    n = len(ids)
    n_train = int(round(0.70 * n))
    n_cal = int(round(0.10 * n))
    n_val = int(round(0.10 * n))
    return {
        "train": ids[:n_train],
        "calibration": ids[n_train:n_train + n_cal],
        "validation": ids[n_train + n_cal:n_train + n_cal + n_val],
        "test": ids[n_train + n_cal + n_val:],
    }


def split_and_scale(frame: pd.DataFrame, split_seed: int) -> tuple[dict[str, tuple[Tensor, Tensor]], float]:
    groups = split_engine_ids(frame["unit"].unique(), split_seed)
    feature_columns = [column for column in frame.columns if column not in {"unit", "rul"}]
    train_frame = frame[frame["unit"].isin(groups["train"])]
    x_scaler = StandardScaler().fit(train_frame[feature_columns])
    y_scaler = StandardScaler().fit(train_frame[["rul"]])

    splits: dict[str, tuple[Tensor, Tensor]] = {}
    for name, ids in groups.items():
        part = frame[frame["unit"].isin(ids)]
        x = x_scaler.transform(part[feature_columns]).astype(np.float32)
        y = y_scaler.transform(part[["rul"]]).astype(np.float32)
        splits[name] = (torch.from_numpy(x), torch.from_numpy(y))
    return splits, float(y_scaler.scale_[0])


@torch.no_grad()
def rmse_rul(model: nn.Module, theta: Tensor, inputs: Tensor, labels: Tensor, y_scale: float) -> float:
    standardized = torch.sqrt(torch.mean((model_outputs(model, theta, inputs) - labels).square()))
    return float(standardized * y_scale)


def train_model(
    model: nn.Module,
    splits: dict[str, tuple[Tensor, Tensor]],
    protocol: Protocol,
    seed: int,
    y_scale: float,
) -> tuple[Tensor, dict[str, float]]:
    x_train, y_train = splits["train"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]
    generator = torch.Generator().manual_seed(seed + 10_000)
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=protocol.batch_size,
        shuffle=True, generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=protocol.learning_rate)
    best_loss = math.inf
    best_theta = flatten_parameters(model)
    stale = 0
    started = time.perf_counter()
    for epoch in range(protocol.epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.mse_loss(model(x_val), y_val))
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_theta = flatten_parameters(model)
            stale = 0
        else:
            stale += 1
            if stale >= protocol.patience:
                break
    return best_theta, {
        "epochs_run": epoch + 1,
        "best_validation_mse": best_loss,
        "base_test_rmse_rul": rmse_rul(model, best_theta, x_test, y_test, y_scale),
        "training_seconds": time.perf_counter() - started,
    }


def run_seed(
    seed: int,
    splits: dict[str, tuple[Tensor, Tensor]],
    protocol: Protocol,
    y_scale: float,
) -> tuple[list[dict], list[dict], dict]:
    set_seed(seed)
    model = CMapssNet(splits["train"][0].shape[1], protocol.hidden_dim)
    theta0, training_metrics = train_model(model, splits, protocol, seed, y_scale)
    x_cal = deterministic_subset(splits["calibration"][0], protocol.calibration_size, 40_000 + seed)
    x_test_measure = deterministic_subset(splits["test"][0], protocol.test_measure_size, 50_000 + seed)

    started = time.perf_counter()
    j_cal = empirical_output_jacobian(model, theta0, x_cal)
    spectral_vectors, eigenvalues = svd_sensitivity_basis(j_cal)
    layer_vectors, _ = structured_basis(j_cal, model)
    basis_seconds = time.perf_counter() - started
    j_test = empirical_output_jacobian(model, theta0, x_test_measure)
    diagonal = j_cal.square().mean(dim=0)
    cumulative = torch.cumsum(eigenvalues, dim=0) / eigenvalues.sum().clamp_min(1e-12)
    effective_rank = float(eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(1e-12))
    summary = {
        "seed": seed,
        **training_metrics,
        "parameter_count": theta0.numel(),
        "calibration_size": x_cal.shape[0],
        "test_measure_size": x_test_measure.shape[0],
        "basis_seconds": basis_seconds,
        "total_calibration_sensitivity": float(eigenvalues.sum()),
        "effective_rank": effective_rank,
        **{f"rho_{k}": float(cumulative[min(k, cumulative.numel()) - 1]) for k in protocol.k_values},
    }

    rows: list[dict] = []
    methods = ("Spectral", "Layer-Structured", "Coordinate", "Random")
    x_test, y_test = splits["test"]
    for direction_id in range(protocol.n_directions):
        generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
        delta = torch.randn(theta0.numel(), generator=generator)
        delta = delta / delta.norm().clamp_min(1e-12) * protocol.delta_norm
        theta_full = theta0 + delta
        full_rmse = rmse_rul(model, theta_full, x_test, y_test, y_scale)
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
                rows.append({
                    "protocol_version": protocol.protocol_version,
                    "seed": seed,
                    "direction_id": direction_id,
                    "k": k,
                    "method": method,
                    "delta_norm": protocol.delta_norm,
                    "calibration_residual_energy": jacobian_energy(j_cal, residual),
                    "test_residual_energy": jacobian_energy(j_test, residual),
                    "test_functional_rmse": float(functional_rmse(model, theta_full, theta_projected, x_test_measure)),
                    "full_update_test_rmse_rul": full_rmse,
                    "projected_update_test_rmse_rul": rmse_rul(model, theta_projected, x_test, y_test, y_scale),
                })

    path_rows: list[dict] = []
    limit = protocol.path_seed_limit or len(protocol.seeds)
    if protocol.path_enabled and protocol.seeds.index(seed) < limit:
        x_path = deterministic_subset(splits["test"][0], protocol.path_measure_size, 60_000 + seed)
        j_base = empirical_output_jacobian(model, theta0, x_path)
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
                    "base_linear_error": math.sqrt(max(jacobian_energy(j_base, residual), 0.0)),
                    "held_out_functional_rmse": float(functional_rmse(model, theta_full, theta_projected, x_path)),
                    "held_out_path_length": float(path_length(model, theta_projected, theta_full, x_path, protocol.path_steps)),
                    "path_steps": protocol.path_steps,
                    "path_measure_size": protocol.path_measure_size,
                })
    return rows, path_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.config)
    result_dir = Path(protocol.result_dir)
    if not result_dir.is_absolute():
        result_dir = PROJECT_ROOT / result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(protocol.__dict__, stream, indent=2)

    frame = load_training_frame(Path(protocol.data_dir), protocol.subset, protocol.rul_cap)
    splits, y_scale = split_and_scale(frame, protocol.split_seed)
    print("split_counts=" + str({name: values[0].shape[0] for name, values in splits.items()}), flush=True)
    main_csv = result_dir / "direction_level_results.csv"
    path_csv = result_dir / "path_results.csv"
    if main_csv.exists() or path_csv.exists():
        raise FileExistsError(f"result directory already contains row-level output: {result_dir}")

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for seed in protocol.seeds:
        started = time.perf_counter()
        rows, path_rows, summary = run_seed(seed, splits, protocol, y_scale)
        append_rows(main_csv, list(rows[0]), rows)
        if path_rows:
            append_rows(path_csv, list(path_rows[0]), path_rows)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"seed={seed} test_rmse={summary['base_test_rmse_rul']:.3f} "
            f"effective_rank={summary['effective_rank']:.2f} elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    summarize_and_plot(all_rows, summaries, result_dir, figure_prefix="cmapss")
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
