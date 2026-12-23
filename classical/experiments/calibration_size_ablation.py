"""Finite-sample stability of sensitivity subspaces on saved checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.miniboone_controlled import (
    deterministic_subset,
    jacobian_energy,
    structured_basis,
    svd_sensitivity_basis,
)
from experiments.structure_ablation import (
    bootstrap_mean_interval,
    load_problem,
    read_json,
    resolve_project_path,
)
from src.sensitivity_subspace import empirical_output_jacobian, functional_rmse, project_update


METHODS = ("Lie-Structured", "Spectral")
COLORS = {"Lie-Structured": "#ff7f0e", "Spectral": "#1f77b4"}


def subspace_distance(basis: Tensor, reference: Tensor) -> float:
    """Normalized chordal distance in [0, 1] for equal-rank subspaces."""
    if torch.equal(basis, reference):
        return 0.0
    singular_values = torch.linalg.svdvals(basis.T @ reference).clamp(0.0, 1.0)
    return float(torch.sqrt(torch.clamp(1.0 - singular_values.square(), min=0.0).mean()))


def run_dataset(
    dataset: str,
    dataset_spec: dict,
    settings: dict,
    seed_limit: int | None,
    direction_limit: int | None,
    repetition_limit: int | None,
) -> tuple[list[dict], list[dict]]:
    protocol = read_json(resolve_project_path(dataset_spec["config"]))
    checkpoint_dir = resolve_project_path(dataset_spec["checkpoint_dir"])
    model, splits = load_problem(dataset, protocol)
    seeds = protocol["seeds"][:seed_limit] if seed_limit else protocol["seeds"]
    directions = direction_limit or settings["directions_per_seed"]
    repetitions = repetition_limit or settings["calibration_repetitions"]
    sizes = sorted(settings["calibration_sizes"])
    max_size = max(sizes)

    rows: list[dict] = []
    basis_rows: list[dict] = []
    for seed in seeds:
        started = time.perf_counter()
        checkpoint = checkpoint_dir / f"theta_seed_{seed}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        theta0 = torch.load(checkpoint, map_location="cpu", weights_only=True).detach()
        x_test = deterministic_subset(
            splits["test"][0], settings["test_measure_size"], 50_000 + seed
        )
        j_test = empirical_output_jacobian(model, theta0, x_test)

        deltas: list[Tensor] = []
        for direction_id in range(directions):
            generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
            delta = torch.randn(theta0.numel(), generator=generator, dtype=theta0.dtype)
            deltas.append(delta / delta.norm().clamp_min(1e-12) * settings["delta_norm"])

        for repetition in range(repetitions):
            x_pool = deterministic_subset(
                splits["calibration"][0],
                max_size,
                80_000 + 1_000 * seed + repetition,
            )
            j_pool = empirical_output_jacobian(model, theta0, x_pool)
            spectral_reference, _ = svd_sensitivity_basis(j_pool)
            structured_reference, _ = structured_basis(j_pool, model)
            references = {
                "Lie-Structured": structured_reference[:, : settings["k"]],
                "Spectral": spectral_reference[:, : settings["k"]],
            }

            for calibration_size in sizes:
                j_cal = j_pool[:calibration_size]
                if calibration_size == max_size:
                    # This endpoint defines the finite-sample reference itself.
                    bases = references
                else:
                    spectral_vectors, _ = svd_sensitivity_basis(j_cal)
                    structured_vectors, _ = structured_basis(j_cal, model)
                    bases = {
                        "Lie-Structured": structured_vectors[:, : settings["k"]],
                        "Spectral": spectral_vectors[:, : settings["k"]],
                    }
                for method, basis in bases.items():
                    basis_rows.append(
                        {
                            "protocol_version": settings["protocol_version"],
                            "dataset": dataset,
                            "seed": seed,
                            "repetition": repetition,
                            "method": method,
                            "k": settings["k"],
                            "calibration_size": calibration_size,
                            "subspace_distance_to_512": subspace_distance(
                                basis, references[method]
                            ),
                        }
                    )
                    for direction_id, delta in enumerate(deltas):
                        projected = project_update(delta, basis)
                        residual = delta - projected
                        rows.append(
                            {
                                "protocol_version": settings["protocol_version"],
                                "dataset": dataset,
                                "seed": seed,
                                "repetition": repetition,
                                "direction_id": direction_id,
                                "method": method,
                                "k": settings["k"],
                                "calibration_size": calibration_size,
                                "test_measure_size": settings["test_measure_size"],
                                "delta_norm": settings["delta_norm"],
                                "calibration_residual_energy": jacobian_energy(j_cal, residual),
                                "test_residual_energy": jacobian_energy(j_test, residual),
                                "test_functional_rmse": float(
                                    functional_rmse(
                                        model, theta0 + delta, theta0 + projected, x_test
                                    )
                                ),
                            }
                        )
        elapsed = time.perf_counter() - started
        print(
            f"dataset={dataset} seed={seed} repetitions={repetitions} "
            f"directions={directions} elapsed={elapsed:.1f}s",
            flush=True,
        )
    return rows, basis_rows


def aggregate(rows: list[dict], basis_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    basis = pd.DataFrame(basis_rows)
    per_repetition = frame.groupby(
        ["dataset", "seed", "repetition", "method", "calibration_size"], as_index=False
    ).agg(
        test_functional_rmse=("test_functional_rmse", "mean"),
        test_residual_energy=("test_residual_energy", "mean"),
        calibration_residual_energy=("calibration_residual_energy", "mean"),
    )
    per_repetition["test_to_calibration_energy_ratio"] = (
        per_repetition["test_residual_energy"]
        / per_repetition["calibration_residual_energy"].clip(lower=1e-30)
    )
    by_seed = per_repetition.groupby(
        ["dataset", "seed", "method", "calibration_size"], as_index=False
    )[
        [
            "test_functional_rmse",
            "test_residual_energy",
            "calibration_residual_energy",
            "test_to_calibration_energy_ratio",
        ]
    ].mean()
    basis_by_seed = basis.groupby(
        ["dataset", "seed", "method", "calibration_size"], as_index=False
    )["subspace_distance_to_512"].mean()
    return by_seed, basis_by_seed


def summarize(
    rows: list[dict], basis_rows: list[dict], settings: dict, result_dir: Path
) -> None:
    frame = pd.DataFrame(rows)
    basis = pd.DataFrame(basis_rows)
    frame.to_csv(result_dir / "calibration_ablation_rows.csv", index=False)
    basis.to_csv(result_dir / "calibration_ablation_basis.csv", index=False)
    by_seed, basis_by_seed = aggregate(rows, basis_rows)
    by_seed.to_csv(result_dir / "calibration_ablation_by_seed.csv", index=False)
    basis_by_seed.to_csv(result_dir / "calibration_ablation_basis_by_seed.csv", index=False)

    metric_frames = {
        "test_functional_rmse": by_seed,
        "test_residual_energy": by_seed,
        "test_to_calibration_energy_ratio": by_seed,
        "subspace_distance_to_512": basis_by_seed,
    }
    summary_rows: list[dict] = []
    for metric, source in metric_frames.items():
        for (dataset, method, size), group in source.groupby(
            ["dataset", "method", "calibration_size"], sort=False
        ):
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(
                values,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + int(size) + METHODS.index(method),
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "calibration_size": size,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": values.mean(),
                    "std_across_seeds": values.std(ddof=1) if len(values) > 1 else 0.0,
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )
    pd.DataFrame(summary_rows).to_csv(
        result_dir / "calibration_ablation_summary.csv", index=False
    )

    paired_rows: list[dict] = []
    for dataset in settings["datasets"]:
        chosen = by_seed[by_seed["dataset"] == dataset]
        for size in settings["calibration_sizes"]:
            pivot = chosen[chosen["calibration_size"] == size].pivot(
                index="seed", columns="method", values="test_functional_rmse"
            )
            difference = (pivot["Lie-Structured"] - pivot["Spectral"]).to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(
                difference,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + 10_000 + int(size),
            )
            paired_rows.append(
                {
                    "dataset": dataset,
                    "calibration_size": size,
                    "comparison": "Lie-Structured minus Spectral",
                    "n_seeds": len(difference),
                    "mean_paired_difference": difference.mean(),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )
    pd.DataFrame(paired_rows).to_csv(
        result_dir / "calibration_ablation_paired.csv", index=False
    )

    datasets = list(settings["datasets"])
    sizes = np.asarray(settings["calibration_sizes"], dtype=float)
    fig, axes = plt.subplots(2, len(datasets), figsize=(11.2, 6.25), constrained_layout=True)
    for column, dataset in enumerate(datasets):
        for method in METHODS:
            selected = by_seed[
                (by_seed["dataset"] == dataset) & (by_seed["method"] == method)
            ]
            basis_selected = basis_by_seed[
                (basis_by_seed["dataset"] == dataset)
                & (basis_by_seed["method"] == method)
            ]
            means, lows, highs = [], [], []
            distance_means, distance_lows, distance_highs = [], [], []
            for size in settings["calibration_sizes"]:
                values = selected[selected["calibration_size"] == size][
                    "test_functional_rmse"
                ].to_numpy(dtype=float)
                low, high = bootstrap_mean_interval(
                    values,
                    settings["bootstrap_repetitions"],
                    settings["bootstrap_seed"] + column * 100 + int(size),
                )
                means.append(values.mean())
                lows.append(low)
                highs.append(high)
                distances = basis_selected[basis_selected["calibration_size"] == size][
                    "subspace_distance_to_512"
                ].to_numpy(dtype=float)
                dlow, dhigh = bootstrap_mean_interval(
                    distances,
                    settings["bootstrap_repetitions"],
                    settings["bootstrap_seed"] + 5_000 + column * 100 + int(size),
                )
                distance_means.append(distances.mean())
                distance_lows.append(dlow)
                distance_highs.append(dhigh)

            means_array = np.asarray(means)
            axes[0, column].plot(sizes, means_array, marker="o", lw=2.0, color=COLORS[method], label=method)
            axes[0, column].fill_between(sizes, lows, highs, color=COLORS[method], alpha=0.14)
            distance_array = np.asarray(distance_means)
            axes[1, column].plot(sizes, distance_array, marker="o", lw=2.0, color=COLORS[method], label=method)
            axes[1, column].fill_between(
                sizes, distance_lows, distance_highs, color=COLORS[method], alpha=0.14
            )

        axes[0, column].set_title(
            f"({chr(97 + column)}) {dataset}", loc="left", fontweight="bold"
        )
        axes[0, column].set_ylabel("Held-out functional RMSE" if column == 0 else "")
        axes[1, column].set_ylabel("Subspace distance to $N_{cal}=512$" if column == 0 else "")
        axes[1, column].set_xlabel("Calibration samples, $N_{cal}$")
        for row in range(2):
            axes[row, column].set_xscale("log", base=2)
            axes[row, column].set_xticks(sizes, [str(int(value)) for value in sizes])
            axes[row, column].grid(alpha=0.25)
            axes[row, column].spines[["top", "right"]].set_visible(False)
    axes[0, -1].legend(frameon=False, loc="best")
    fig.savefig(result_dir / "calibration_size_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "calibration_size_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(settings, stream, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/calibration_size_ablation.json"
    )
    parser.add_argument("--seed-limit", type=int)
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument("--repetition-limit", type=int)
    parser.add_argument("--result-dir", type=Path)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    settings = read_json(config_path)
    result_dir = args.result_dir or resolve_project_path(settings["result_dir"])
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"result directory is not empty: {result_dir}")
    result_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    all_basis_rows: list[dict] = []
    for dataset, spec in settings["datasets"].items():
        rows, basis_rows = run_dataset(
            dataset,
            spec,
            settings,
            args.seed_limit,
            args.direction_limit,
            args.repetition_limit,
        )
        all_rows.extend(rows)
        all_basis_rows.extend(basis_rows)
    summarize(all_rows, all_basis_rows, settings, result_dir)
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
