"""Sensitivity-structure ablation on saved v3 checkpoints.

The experiment progressively removes correlations from the empirical
sensitivity covariance while holding rank, calibration data, held-out measure,
and paired isotropic perturbations fixed.  It never retrains a model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.casp_extended import CASPNet, load_raw_dataset as load_casp, split_and_scale as split_casp
from experiments.cmapss_controlled import CMapssNet, load_training_frame, split_and_scale as split_cmapss
from experiments.miniboone_controlled import (
    MiniBooNENet,
    deterministic_subset,
    jacobian_energy,
    load_raw_dataset as load_miniboone,
    split_and_scale as split_miniboone,
    structured_basis,
    svd_sensitivity_basis,
)
from src.sensitivity_subspace import empirical_output_jacobian, functional_rmse, project_update


METHODS = ("Random Subspace", "Diagonal Sensitivity", "Lie-Structured", "Spectral")
COLORS = {
    "Random Subspace": "#d62728",
    "Diagonal Sensitivity": "#8c564b",
    "Lie-Structured": "#ff7f0e",
    "Spectral": "#1f77b4",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_problem(dataset: str, protocol: dict) -> tuple[nn.Module, dict[str, tuple[Tensor, Tensor]]]:
    if dataset == "C-MAPSS":
        frame = load_training_frame(Path(protocol["data_dir"]), protocol["subset"], protocol["rul_cap"])
        splits, _ = split_cmapss(frame, protocol["split_seed"])
        model = CMapssNet(splits["train"][0].shape[1], protocol["hidden_dim"])
    elif dataset == "MiniBooNE":
        features, labels = load_miniboone(Path(protocol["data_path"]))
        splits = split_miniboone(features, labels, protocol["split_seed"])
        model = MiniBooNENet(splits["train"][0].shape[1], protocol["hidden_dim"])
    elif dataset == "CASP":
        features, target = load_casp(Path(protocol["data_path"]))
        splits = split_casp(features, target, protocol["split_seed"])
        model = CASPNet(splits["train"][0].shape[1], protocol["hidden_dim"])
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    model.eval()
    return model, splits


def random_basis(parameter_count: int, k: int, seed: int, dtype: torch.dtype) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(parameter_count, k, generator=generator, dtype=dtype)
    basis, _ = torch.linalg.qr(gaussian, mode="reduced")
    return basis


def diagonal_projection(delta: Tensor, diagonal: Tensor, k: int) -> Tensor:
    indices = torch.topk(diagonal, k=k).indices
    projected = torch.zeros_like(delta)
    projected[indices] = delta[indices]
    return projected


def bootstrap_mean_interval(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    if values.size < 2:
        return float(values.mean()), float(values.mean())
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repetitions, values.size), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def run_dataset(
    dataset: str,
    dataset_spec: dict,
    settings: dict,
    seed_limit: int | None,
    direction_limit: int | None,
) -> list[dict]:
    protocol_path = resolve_project_path(dataset_spec["config"])
    protocol = read_json(protocol_path)
    checkpoint_dir = resolve_project_path(dataset_spec["checkpoint_dir"])
    model, splits = load_problem(dataset, protocol)

    seeds = protocol["seeds"][:seed_limit] if seed_limit else protocol["seeds"]
    directions = direction_limit or settings["directions_per_seed"]
    rows: list[dict] = []
    for seed in seeds:
        started = time.perf_counter()
        checkpoint = checkpoint_dir / f"theta_seed_{seed}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        theta0 = torch.load(checkpoint, map_location="cpu", weights_only=True).detach()
        x_cal = deterministic_subset(
            splits["calibration"][0], settings["calibration_size"], 40_000 + seed
        )
        x_test = deterministic_subset(
            splits["test"][0], settings["test_measure_size"], 50_000 + seed
        )
        j_cal = empirical_output_jacobian(model, theta0, x_cal)
        j_test = empirical_output_jacobian(model, theta0, x_test)
        spectral_vectors, _ = svd_sensitivity_basis(j_cal)
        structured_vectors, _ = structured_basis(j_cal, model)
        diagonal = j_cal.square().mean(dim=0)

        k = min(int(settings["k"]), spectral_vectors.shape[1], structured_vectors.shape[1])
        for direction_id in range(directions):
            generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
            delta = torch.randn(theta0.numel(), generator=generator, dtype=theta0.dtype)
            delta = delta / delta.norm().clamp_min(1e-12) * settings["delta_norm"]
            theta_full = theta0 + delta
            random_vectors = random_basis(
                theta0.numel(), 20, 20_000_000 + 100_000 * seed + direction_id, theta0.dtype
            )
            projections = {
                "Random Subspace": project_update(delta, random_vectors[:, :k]),
                "Diagonal Sensitivity": diagonal_projection(delta, diagonal, k),
                "Lie-Structured": project_update(delta, structured_vectors[:, :k]),
                "Spectral": project_update(delta, spectral_vectors[:, :k]),
            }
            for method, projected in projections.items():
                residual = delta - projected
                rows.append(
                    {
                        "protocol_version": settings["protocol_version"],
                        "dataset": dataset,
                        "seed": seed,
                        "direction_id": direction_id,
                        "method": method,
                        "k": k,
                        "calibration_size": settings["calibration_size"],
                        "test_measure_size": settings["test_measure_size"],
                        "delta_norm": settings["delta_norm"],
                        "calibration_residual_energy": jacobian_energy(j_cal, residual),
                        "test_residual_energy": jacobian_energy(j_test, residual),
                        "test_functional_rmse": float(
                            functional_rmse(model, theta_full, theta0 + projected, x_test)
                        ),
                    }
                )
        elapsed = time.perf_counter() - started
        print(f"dataset={dataset} seed={seed} directions={directions} elapsed={elapsed:.1f}s", flush=True)
    return rows


def summarize(rows: list[dict], settings: dict, result_dir: Path) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(result_dir / "structure_ablation_rows.csv", index=False)

    metrics = ["test_residual_energy", "test_functional_rmse"]
    by_seed = frame.groupby(["dataset", "seed", "method"], as_index=False)[metrics].mean()
    by_seed.to_csv(result_dir / "structure_ablation_by_seed.csv", index=False)

    summary_rows: list[dict] = []
    for (dataset, method), group in by_seed.groupby(["dataset", "method"], sort=False):
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(
                values,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + METHODS.index(method),
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": values.mean(),
                    "std_across_seeds": values.std(ddof=1) if len(values) > 1 else 0.0,
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )
    pd.DataFrame(summary_rows).to_csv(result_dir / "structure_ablation_summary.csv", index=False)

    paired_rows: list[dict] = []
    for dataset in frame["dataset"].drop_duplicates():
        pivot = by_seed[by_seed["dataset"] == dataset].pivot(
            index="seed", columns="method", values="test_functional_rmse"
        )
        spectral = pivot["Spectral"].to_numpy(dtype=float)
        for comparator in METHODS[:-1]:
            comparison = pivot[comparator].to_numpy(dtype=float)
            difference = comparison - spectral
            low, high = bootstrap_mean_interval(
                difference,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + 100 + METHODS.index(comparator),
            )
            paired_rows.append(
                {
                    "dataset": dataset,
                    "comparison": f"{comparator} minus Spectral",
                    "n_seeds": len(difference),
                    "mean_paired_difference": difference.mean(),
                    "mean_reduction_percent": 100.0 * difference.mean() / comparison.mean(),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )
    pd.DataFrame(paired_rows).to_csv(result_dir / "structure_ablation_paired.csv", index=False)

    datasets = list(settings["datasets"])
    fig, axes = plt.subplots(1, len(datasets), figsize=(11.2, 3.55), constrained_layout=True)
    if len(datasets) == 1:
        axes = [axes]
    x = np.arange(len(METHODS))
    for panel, (axis, dataset) in enumerate(zip(axes, datasets)):
        selected = by_seed[by_seed["dataset"] == dataset]
        for position, method in enumerate(METHODS):
            values = selected[selected["method"] == method]["test_functional_rmse"].to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(
                values,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + panel * 10 + position,
            )
            mean = values.mean()
            axis.errorbar(
                position,
                mean,
                yerr=np.array([[mean - low], [high - mean]]),
                fmt="o",
                ms=7,
                capsize=4,
                lw=1.8,
                color=COLORS[method],
            )
            axis.scatter(np.full(values.shape, position) + np.linspace(-0.09, 0.09, len(values)), values,
                         s=13, alpha=0.30, color=COLORS[method], edgecolors="none")
        axis.set_title(f"({chr(97 + panel)}) {dataset}", loc="left", fontweight="bold")
        axis.set_xticks(x, ["Random", "Diagonal", "Lie-Structured", "Spectral"], rotation=18)
        axis.set_ylabel("Held-out functional RMSE" if panel == 0 else "")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(result_dir / "structure_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "structure_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(settings, stream, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/structure_ablation.json")
    parser.add_argument("--seed-limit", type=int)
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument("--result-dir", type=Path)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    settings = read_json(config_path)
    result_dir = args.result_dir or resolve_project_path(settings["result_dir"])
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"result directory is not empty: {result_dir}")
    result_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for dataset, spec in settings["datasets"].items():
        all_rows.extend(run_dataset(dataset, spec, settings, args.seed_limit, args.direction_limit))
    summarize(all_rows, settings, result_dir)
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
