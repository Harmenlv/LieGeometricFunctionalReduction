"""Nested-grid convergence check for the straight-path functional bound."""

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

from experiments.miniboone_controlled import deterministic_subset, svd_sensitivity_basis
from experiments.structure_ablation import (
    bootstrap_mean_interval,
    load_problem,
    read_json,
    resolve_project_path,
)
from src.sensitivity_subspace import empirical_output_jacobian, model_outputs, project_update


COLORS = {"C-MAPSS": "#1f77b4", "MiniBooNE": "#ff7f0e"}


def nested_indices(maximum_nodes: int, requested_nodes: int) -> Tensor:
    if maximum_nodes < 2 or requested_nodes < 2:
        raise ValueError("quadrature grids require at least two nodes")
    if (maximum_nodes - 1) % (requested_nodes - 1) != 0:
        raise ValueError(
            f"{requested_nodes} nodes are not nested in the {maximum_nodes}-node grid"
        )
    stride = (maximum_nodes - 1) // (requested_nodes - 1)
    return torch.arange(0, maximum_nodes, stride)


def evaluate_path(
    model,
    theta_start: Tensor,
    theta_end: Tensor,
    inputs: Tensor,
    node_counts: list[int],
) -> list[dict]:
    maximum_nodes = max(node_counts)
    velocity = theta_end - theta_start
    grid = torch.linspace(0.0, 1.0, maximum_nodes, dtype=theta_start.dtype)
    tangent_outputs: list[Tensor] = []
    for t in grid:
        theta_t = theta_start + t * velocity
        jacobian = empirical_output_jacobian(model, theta_t, inputs)
        tangent_outputs.append(jacobian @ velocity)
    tangent = torch.stack(tangent_outputs)

    with torch.no_grad():
        direct = (
            model_outputs(model, theta_end, inputs)
            - model_outputs(model, theta_start, inputs)
        ).reshape(-1)
    direct_rmse = torch.sqrt(torch.mean(direct.square())).clamp_min(1e-30)

    results: list[dict] = []
    for nodes in node_counts:
        indices = nested_indices(maximum_nodes, nodes)
        times = grid[indices]
        selected = tangent[indices]
        integrated_output = torch.trapezoid(selected, times, dim=0)
        tangent_norm = torch.sqrt(torch.mean(selected.square(), dim=1).clamp_min(0.0))
        path_length = torch.trapezoid(tangent_norm, times)
        bochner_rmse = torch.sqrt(torch.mean(integrated_output.square()))
        identity_error = torch.sqrt(torch.mean((integrated_output - direct).square()))
        results.append(
            {
                "quadrature_nodes": nodes,
                "direct_functional_rmse": float(direct_rmse),
                "bochner_integral_rmse": float(bochner_rmse),
                "path_length": float(path_length),
                "identity_relative_error": float(identity_error / direct_rmse),
                "bound_slack_ratio": float(path_length / direct_rmse - 1.0),
            }
        )
    reference = next(row["path_length"] for row in results if row["quadrature_nodes"] == maximum_nodes)
    for row in results:
        row["path_length_relative_change_to_max"] = abs(row["path_length"] - reference) / max(
            abs(reference), 1e-30
        )
    return results


def run_dataset(
    dataset: str,
    dataset_spec: dict,
    settings: dict,
    seed_limit: int | None,
    direction_limit: int | None,
) -> list[dict]:
    protocol = read_json(resolve_project_path(dataset_spec["config"]))
    checkpoint_dir = resolve_project_path(dataset_spec["checkpoint_dir"])
    model, splits = load_problem(dataset, protocol)
    # The smallest paths produce output differences near float32 precision.
    # Use float64 so that any reported bound violation reflects quadrature,
    # rather than cancellation in the direct functional difference.
    model = model.double()
    limit = seed_limit or settings["seed_limit"]
    seeds = protocol["seeds"][:limit]
    directions = direction_limit or settings["directions_per_seed"]
    rows: list[dict] = []

    for seed in seeds:
        started = time.perf_counter()
        checkpoint = checkpoint_dir / f"theta_seed_{seed}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        theta0 = torch.load(checkpoint, map_location="cpu", weights_only=True).detach().double()
        x_cal = deterministic_subset(
            splits["calibration"][0], settings["calibration_size"], 40_000 + seed
        ).double()
        x_path = deterministic_subset(
            splits["test"][0], settings["path_measure_size"], 60_000 + seed
        ).double()
        j_cal = empirical_output_jacobian(model, theta0, x_cal)
        spectral_vectors, _ = svd_sensitivity_basis(j_cal)
        basis = spectral_vectors[:, : settings["k"]]
        theta_scale = float(theta0.norm().clamp_min(1e-12))

        for direction_id in range(directions):
            generator = torch.Generator().manual_seed(700_000 * seed + direction_id)
            unit = torch.randn(theta0.numel(), generator=generator, dtype=theta0.dtype)
            unit = unit / unit.norm().clamp_min(1e-12)
            for sign in settings["signs"]:
                signed_unit = sign * unit
                for relative_scale in settings["relative_scales"]:
                    delta = signed_unit * relative_scale * theta_scale
                    projected = project_update(delta, basis)
                    theta_full = theta0 + delta
                    theta_projected = theta0 + projected
                    evaluations = evaluate_path(
                        model,
                        theta_projected,
                        theta_full,
                        x_path,
                        settings["quadrature_nodes"],
                    )
                    for evaluation in evaluations:
                        rows.append(
                            {
                                "protocol_version": settings["protocol_version"],
                                "dataset": dataset,
                                "seed": seed,
                                "direction_id": direction_id,
                                "sign": sign,
                                "relative_scale": relative_scale,
                                "k": settings["k"],
                                "path_measure_size": settings["path_measure_size"],
                                **evaluation,
                            }
                        )
        elapsed = time.perf_counter() - started
        print(
            f"dataset={dataset} seed={seed} paths={directions * len(settings['signs']) * len(settings['relative_scales'])} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
    return rows


def summarize(rows: list[dict], settings: dict, result_dir: Path) -> None:
    frame = pd.DataFrame(rows)
    tolerance = float(settings["bound_tolerance"])
    frame["bound_violation"] = frame["bound_slack_ratio"] < -tolerance
    frame.to_csv(result_dir / "path_resolution_rows.csv", index=False)

    metrics = [
        "path_length_relative_change_to_max",
        "identity_relative_error",
        "bound_slack_ratio",
    ]
    by_seed = frame.groupby(["dataset", "seed", "quadrature_nodes"], as_index=False).agg(
        path_length_relative_change_to_max=("path_length_relative_change_to_max", "mean"),
        identity_relative_error=("identity_relative_error", "mean"),
        bound_slack_ratio=("bound_slack_ratio", "mean"),
        bound_violation_rate=("bound_violation", "mean"),
    )
    by_seed.to_csv(result_dir / "path_resolution_by_seed.csv", index=False)

    summary_rows: list[dict] = []
    for (dataset, nodes), group in by_seed.groupby(["dataset", "quadrature_nodes"], sort=False):
        raw_group = frame[
            (frame["dataset"] == dataset) & (frame["quadrature_nodes"] == nodes)
        ]
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean_interval(
                values,
                settings["bootstrap_repetitions"],
                settings["bootstrap_seed"] + int(nodes),
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "quadrature_nodes": nodes,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": values.mean(),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                    "maximum_over_paths": raw_group[metric].max(),
                }
            )
        summary_rows.append(
            {
                "dataset": dataset,
                "quadrature_nodes": nodes,
                "metric": "bound_violation_rate",
                "n_seeds": group["seed"].nunique(),
                "mean": raw_group["bound_violation"].mean(),
                "bootstrap_95_low": np.nan,
                "bootstrap_95_high": np.nan,
                "maximum_over_paths": raw_group["bound_violation"].max(),
            }
        )
    pd.DataFrame(summary_rows).to_csv(result_dir / "path_resolution_summary.csv", index=False)

    node_counts = settings["quadrature_nodes"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), constrained_layout=True)
    for dataset in settings["datasets"]:
        selected = by_seed[by_seed["dataset"] == dataset]
        for axis, metric, scale in (
            (axes[0], "path_length_relative_change_to_max", 100.0),
            (axes[1], "identity_relative_error", 100.0),
        ):
            means, lows, highs = [], [], []
            for nodes in node_counts:
                values = selected[selected["quadrature_nodes"] == nodes][metric].to_numpy(dtype=float)
                low, high = bootstrap_mean_interval(
                    values,
                    settings["bootstrap_repetitions"],
                    settings["bootstrap_seed"] + 100 * list(settings["datasets"]).index(dataset) + int(nodes),
                )
                means.append(scale * values.mean())
                lows.append(scale * low)
                highs.append(scale * high)
            axis.plot(node_counts, means, marker="o", lw=2.0, color=COLORS[dataset], label=dataset)
            axis.fill_between(node_counts, lows, highs, color=COLORS[dataset], alpha=0.15)
    axes[0].set_title("(a) Path-length convergence", loc="left", fontweight="bold")
    axes[0].set_ylabel("Relative change from 41 nodes (%)")
    axes[1].set_title("(b) Bochner-identity convergence", loc="left", fontweight="bold")
    axes[1].set_ylabel("Relative integration error (%)")
    for axis in axes:
        axis.set_xlabel("Quadrature nodes")
        axis.set_xticks(node_counts)
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.savefig(result_dir / "path_resolution_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "path_resolution_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(settings, stream, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/path_resolution_ablation.json"
    )
    parser.add_argument("--seed-limit", type=int)
    parser.add_argument("--direction-limit", type=int)
    parser.add_argument("--result-dir", type=Path)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    settings = read_json(config_path)
    maximum_nodes = max(settings["quadrature_nodes"])
    for nodes in settings["quadrature_nodes"]:
        nested_indices(maximum_nodes, nodes)
    result_dir = args.result_dir or resolve_project_path(settings["result_dir"])
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"result directory is not empty: {result_dir}")
    result_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for dataset, spec in settings["datasets"].items():
        rows.extend(run_dataset(dataset, spec, settings, args.seed_limit, args.direction_limit))
    summarize(rows, settings, result_dir)
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
