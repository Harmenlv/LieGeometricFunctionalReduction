"""Complete held-out C-MAPSS experiment for sensitivity-subspace reduction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cmapss_controlled import (
    CMapssNet,
    load_training_frame,
    rmse_rul,
    set_seed,
    split_and_scale,
    train_model,
)
from experiments.miniboone_controlled import (
    append_rows,
    deterministic_subset,
    jacobian_energy,
    structured_basis,
    svd_sensitivity_basis,
)
from experiments.miniboone_extended import (
    bootstrap_interval,
    layerwise_svd_atoms,
    layerwise_svd_projection,
    payload_record,
    random_basis,
    topk_magnitude,
)
from src.sensitivity_subspace import (
    empirical_output_jacobian,
    functional_rmse,
    path_length,
    project_update,
)


METHODS = (
    "Full Update",
    "Top-k Magnitude",
    "Layerwise SVD",
    "Random Subspace",
    "Spectral",
    "Lie-Structured",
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
    basis_amortization_updates: int
    bootstrap_repetitions: int
    scale_values: list[float]
    scale_k: int
    scale_directions_per_seed: int
    path_enabled: bool
    path_scales: list[float]
    path_steps: int
    path_measure_size: int
    path_directions_per_seed: int
    path_seed_limit: int | None = None


def load_protocol(path: Path) -> Protocol:
    with path.open("r", encoding="utf-8") as stream:
        return Protocol(**json.load(stream))


def projections_for_update(
    model: CMapssNet,
    delta: Tensor,
    k: int,
    spectral_vectors: Tensor,
    lie_vectors: Tensor,
    random_vectors: Tensor,
) -> tuple[OrderedDict[str, Tensor], int]:
    atoms = layerwise_svd_atoms(model, delta)
    svd_projected, svd_bytes = layerwise_svd_projection(delta, atoms, k)
    projections = OrderedDict(
        (
            ("Full Update", delta),
            ("Top-k Magnitude", topk_magnitude(delta, k)),
            ("Layerwise SVD", svd_projected),
            ("Random Subspace", project_update(delta, random_vectors[:, :k])),
            ("Spectral", project_update(delta, spectral_vectors[:, :k])),
            ("Lie-Structured", project_update(delta, lie_vectors[:, :k])),
        )
    )
    return projections, svd_bytes


def run_seed(
    seed: int,
    splits: dict[str, tuple[Tensor, Tensor]],
    protocol: Protocol,
    y_scale: float,
    result_dir: Path,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    set_seed(seed)
    model = CMapssNet(splits["train"][0].shape[1], protocol.hidden_dim)
    theta0, training_metrics = train_model(model, splits, protocol, seed, y_scale)
    torch.save(theta0, result_dir / f"theta_seed_{seed}.pt")

    x_cal = deterministic_subset(splits["calibration"][0], protocol.calibration_size, 40_000 + seed)
    x_test_measure = deterministic_subset(splits["test"][0], protocol.test_measure_size, 50_000 + seed)
    started = time.perf_counter()
    j_cal = empirical_output_jacobian(model, theta0, x_cal)
    spectral_vectors, eigenvalues = svd_sensitivity_basis(j_cal)
    lie_vectors, _ = structured_basis(j_cal, model)
    basis_seconds = time.perf_counter() - started
    j_test = empirical_output_jacobian(model, theta0, x_test_measure)
    cumulative = torch.cumsum(eigenvalues, dim=0) / eigenvalues.sum().clamp_min(1e-12)
    summary = {
        "seed": seed,
        **training_metrics,
        "parameter_count": theta0.numel(),
        "basis_seconds": basis_seconds,
        "effective_rank": float(
            eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(1e-12)
        ),
        **{
            f"rho_{k}": float(cumulative[min(k, cumulative.numel()) - 1])
            for k in protocol.k_values
        },
    }

    x_test, y_test = splits["test"]
    rows: list[dict] = []
    max_k = max(20, max(protocol.k_values))
    for direction_id in range(protocol.n_directions):
        generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
        delta = torch.randn(theta0.numel(), generator=generator)
        delta = delta / delta.norm().clamp_min(1e-12) * protocol.delta_norm
        theta_full = theta0 + delta
        full_rmse = rmse_rul(model, theta_full, x_test, y_test, y_scale)
        random_vectors = random_basis(
            theta0.numel(), max_k, 20_000_000 + 100_000 * seed + direction_id, theta0.dtype
        )
        for k in protocol.k_values:
            projections, svd_bytes = projections_for_update(
                model, delta, k, spectral_vectors, lie_vectors, random_vectors
            )
            for method, projected in projections.items():
                residual = delta - projected
                payload = payload_record(
                    method, k, theta0.numel(), svd_bytes,
                    protocol.basis_amortization_updates,
                )
                rows.append({
                    "protocol_version": protocol.protocol_version,
                    "seed": seed,
                    "direction_id": direction_id,
                    "k": k,
                    "method": method,
                    "delta_norm": protocol.delta_norm,
                    **payload,
                    "calibration_residual_energy": jacobian_energy(j_cal, residual),
                    "test_residual_energy": jacobian_energy(j_test, residual),
                    "test_functional_rmse": float(
                        functional_rmse(model, theta_full, theta0 + projected, x_test_measure)
                    ),
                    "full_update_test_rmse_rul": full_rmse,
                    "projected_update_test_rmse_rul": rmse_rul(
                        model, theta0 + projected, x_test, y_test, y_scale
                    ),
                })

    scale_rows: list[dict] = []
    k_scale = min(protocol.scale_k, max_k)
    for direction_id in range(protocol.scale_directions_per_seed):
        generator = torch.Generator().manual_seed(500_000 * seed + direction_id)
        unit = torch.randn(theta0.numel(), generator=generator)
        unit = unit / unit.norm().clamp_min(1e-12)
        random_vectors = random_basis(
            theta0.numel(), k_scale, 950_000 * seed + direction_id, theta0.dtype
        )
        unit_projections, _ = projections_for_update(
            model, unit, k_scale, spectral_vectors, lie_vectors, random_vectors
        )
        for scale in protocol.scale_values:
            delta = unit * scale
            theta_full = theta0 + delta
            for method, unit_projected in unit_projections.items():
                projected = unit_projected * scale
                scale_rows.append({
                    "protocol_version": protocol.protocol_version,
                    "seed": seed,
                    "direction_id": direction_id,
                    "k": k_scale,
                    "scale": scale,
                    "method": method,
                    "held_out_functional_rmse": float(
                        functional_rmse(model, theta_full, theta0 + projected, x_test_measure)
                    ),
                })

    path_rows: list[dict] = []
    limit = protocol.path_seed_limit or len(protocol.seeds)
    if protocol.path_enabled and protocol.seeds.index(seed) < limit:
        x_path = deterministic_subset(splits["test"][0], protocol.path_measure_size, 60_000 + seed)
        j_base = empirical_output_jacobian(model, theta0, x_path)
        theta_scale = float(theta0.norm().clamp_min(1e-12))
        for direction_id in range(protocol.path_directions_per_seed):
            generator = torch.Generator().manual_seed(700_000 * seed + direction_id)
            unit = torch.randn(theta0.numel(), generator=generator)
            unit = unit / unit.norm().clamp_min(1e-12)
            for sign in (-1, 1):
                signed_unit = sign * unit
                for scale in protocol.path_scales:
                    delta = signed_unit * scale * theta_scale
                    projected = project_update(delta, spectral_vectors[:, :k_scale])
                    theta_full = theta0 + delta
                    theta_projected = theta0 + projected
                    residual = delta - projected
                    path_rows.append({
                        "protocol_version": protocol.protocol_version,
                        "seed": seed,
                        "direction_id": direction_id,
                        "sign": sign,
                        "k": k_scale,
                        "relative_scale": scale,
                        "scale": float(delta.norm()),
                        "base_linear_error": math.sqrt(max(jacobian_energy(j_base, residual), 0.0)),
                        "held_out_functional_rmse": float(
                            functional_rmse(model, theta_full, theta_projected, x_path)
                        ),
                        "held_out_path_length": float(
                            path_length(
                                model, theta_projected, theta_full, x_path,
                                protocol.path_steps,
                            )
                        ),
                        "path_steps": protocol.path_steps,
                        "path_measure_size": protocol.path_measure_size,
                    })
    return rows, scale_rows, path_rows, summary


def seed_aggregate(frame: pd.DataFrame, value: str, groups: list[str]) -> pd.DataFrame:
    per_seed = frame.groupby(groups + ["seed"], as_index=False)[value].mean()
    return per_seed.groupby(groups)[value].agg(["mean", "std"]).reset_index()


def write_summary(
    rows: list[dict],
    scale_rows: list[dict],
    path_rows: list[dict],
    summaries: list[dict],
    result_dir: Path,
    protocol: Protocol,
) -> None:
    pd.DataFrame(summaries).to_csv(result_dir / "seed_summary.csv", index=False)
    main = pd.DataFrame(rows)
    scales = pd.DataFrame(scale_rows)
    paths = pd.DataFrame(path_rows)

    functional = seed_aggregate(main, "test_functional_rmse", ["method", "k"])
    functional = functional.rename(columns={"mean": "mean_test_functional_rmse", "std": "std_over_model_seeds"})
    residual = seed_aggregate(main, "test_residual_energy", ["method", "k"])
    residual = residual.rename(columns={"mean": "mean_test_residual_energy", "std": "std_test_residual_energy"})
    payload = main.groupby(["method", "k"], as_index=False)[
        ["amortized_payload_bytes", "amortized_payload_ratio"]
    ].mean()
    aggregate = functional.merge(residual, on=["method", "k"]).merge(payload, on=["method", "k"])
    aggregate.to_csv(result_dir / "aggregate_by_seed.csv", index=False)

    paired_rows: list[dict] = []
    spectral = main[main["method"] == "Spectral"]
    for method in METHODS:
        if method in {"Full Update", "Spectral"}:
            continue
        for k in protocol.k_values:
            comparator = main[(main["method"] == method) & (main["k"] == k)]
            reference = spectral[spectral["k"] == k]
            merged = comparator.merge(
                reference, on=["seed", "direction_id", "k"], suffixes=("_method", "_spectral")
            )
            merged["difference"] = (
                merged["test_functional_rmse_method"] - merged["test_functional_rmse_spectral"]
            )
            seed_differences = merged.groupby("seed")["difference"].mean().to_numpy()
            low, high = bootstrap_interval(
                seed_differences, protocol.bootstrap_repetitions,
                80_000 + 101 * k + METHODS.index(method),
            )
            paired_rows.append({
                "comparator": method,
                "k": k,
                "mean_comparator_minus_spectral": seed_differences.mean(),
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
                "spectral_direction_wins": int((merged["difference"] > 0).sum()),
                "n_paired_directions": len(merged),
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(result_dir / "paired_statistics.csv", index=False)

    scale_aggregate = seed_aggregate(scales, "held_out_functional_rmse", ["method", "scale"])
    scale_aggregate.to_csv(result_dir / "scale_aggregate_by_seed.csv", index=False)

    colors = {
        "Spectral": "#1f77b4",
        "Lie-Structured": "#ff7f0e",
        "Top-k Magnitude": "#2ca02c",
        "Layerwise SVD": "#9467bd",
        "Random Subspace": "#d62728",
    }
    plotted = [method for method in METHODS if method != "Full Update"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), dpi=160)
    for method in plotted:
        chosen = aggregate[aggregate["method"] == method].sort_values("k")
        axes[0].plot(chosen["k"], 1e6 * chosen["mean_test_residual_energy"], marker="o", lw=2, label=method, color=colors[method])
        axes[0].fill_between(
            chosen["k"],
            1e6 * np.maximum(chosen["mean_test_residual_energy"] - chosen["std_test_residual_energy"], 0),
            1e6 * (chosen["mean_test_residual_energy"] + chosen["std_test_residual_energy"]),
            color=colors[method], alpha=0.12,
        )
        axes[1].plot(chosen["k"], chosen["mean_test_functional_rmse"], marker="o", lw=2, label=method, color=colors[method])
        axes[1].fill_between(
            chosen["k"],
            np.maximum(chosen["mean_test_functional_rmse"] - chosen["std_over_model_seeds"], 0),
            chosen["mean_test_functional_rmse"] + chosen["std_over_model_seeds"],
            color=colors[method], alpha=0.12,
        )
    axes[0].set_title(r"$\mathbf{(a)}$ Held-out residual sensitivity", loc="left", y=1.02, pad=7, fontweight="normal")
    axes[0].set_ylabel(r"Residual sensitivity energy ($\times10^{-6}$)")
    axes[1].set_title(r"$\mathbf{(b)}$ Held-out functional discrepancy", loc="left", y=1.02, pad=7, fontweight="normal")
    axes[1].set_ylabel("Held-out functional RMSE")
    for axis in axes:
        axis.set_xlabel("Retained dimension, $k$")
        axis.set_xticks(protocol.k_values)
        axis.grid(alpha=0.23)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[1].legend(frameon=True, framealpha=0.92, edgecolor="0.85", fontsize=8.3, loc="center right")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.15, top=0.90, wspace=0.28)
    fig.savefig(result_dir / "cmapss_extended_main.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "cmapss_extended_main.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), dpi=160)
    ax_scale, ax_ratio = axes
    scale_seed = scales.groupby(["seed", "scale", "method"], as_index=False)["held_out_functional_rmse"].mean()
    scale_wide = scale_seed.pivot(index=["seed", "scale"], columns="method", values="held_out_functional_rmse").reset_index()
    for method in ("Top-k Magnitude", "Layerwise SVD", "Spectral", "Lie-Structured"):
        scale_wide[method] = 100.0 * (
            1.0 - scale_wide[method] / scale_wide["Random Subspace"]
        )
        chosen = seed_aggregate(scale_wide, method, ["scale"]).sort_values("scale")
        ax_scale.errorbar(
            chosen["scale"], chosen["mean"], yerr=chosen["std"], marker="o",
            lw=2, capsize=3, label=method, color=colors[method],
        )
    ax_scale.axhline(0.0, color=colors["Random Subspace"], lw=1.2, ls=":", label="Random reference")
    ax_scale.set_xscale("log")
    ax_scale.set_xlabel(r"Perturbation scale, $\|\delta\|_2$")
    ax_scale.set_ylabel("Error reduction vs. Random Subspace (%)")
    ax_scale.set_title(rf"(a) Persistence of compression gain at $k={protocol.scale_k}$", loc="left", fontweight="semibold")
    ax_scale.legend(frameon=False, fontsize=8.0, loc="center left")

    path_scale_column = "relative_scale" if "relative_scale" in paths else "scale"
    paths["linear_relative_error"] = 100.0 * (
        paths["base_linear_error"] / paths["held_out_functional_rmse"] - 1.0
    )
    paths["path_relative_error"] = 100.0 * (
        paths["held_out_path_length"] / paths["held_out_functional_rmse"] - 1.0
    )
    per_seed_path = paths.groupby(["seed", path_scale_column], as_index=False)[
        ["linear_relative_error", "path_relative_error"]
    ].mean()
    for column, label, color, marker, linestyle in (
        ("linear_relative_error", "Base-point linear estimate", "#d95f02", "s", "--"),
        ("path_relative_error", "Sensitivity path length", "#1b9e77", "^", "-."),
    ):
        chosen = seed_aggregate(per_seed_path, column, [path_scale_column]).sort_values(path_scale_column)
        ax_ratio.errorbar(
            chosen[path_scale_column], chosen["mean"], yerr=chosen["std"], marker=marker,
            lw=2, capsize=3, linestyle=linestyle, color=color, label=label,
        )
    ax_ratio.axhline(0.0, color="0.35", lw=1.1, ls=":", label="exact agreement")
    ax_ratio.set_xscale("log")
    ax_ratio.set_xlabel(r"Perturbation scale, $\|\delta\|_2$")
    ax_ratio.set_ylabel("Relative error to direct discrepancy (%)")
    path_seeds = paths["seed"].nunique()
    path_directions = paths[["seed", "direction_id"]].drop_duplicates().shape[0]
    ax_ratio.set_title(
        rf"(b) Local approximation vs. path bound ({path_seeds} seeds, {path_directions} paths)",
        loc="left", fontweight="semibold",
    )
    ax_ratio.legend(frameon=False, fontsize=8.3)
    for axis in axes:
        axis.grid(True, which="major", alpha=0.23)
        axis.grid(True, which="minor", alpha=0.10)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.15, top=0.90, wspace=0.28)
    fig.savefig(result_dir / "cmapss_nonlocal_validation.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "cmapss_nonlocal_validation.pdf", bbox_inches="tight")
    plt.close(fig)

    k = protocol.scale_k
    at_k = aggregate[aggregate["k"] == k].set_index("method")
    spectral_rmse = at_k.loc["Spectral", "mean_test_functional_rmse"]
    lines = [
        "# C-MAPSS extended held-out report",
        "",
        f"Protocol `{protocol.protocol_version}` uses engine-disjoint 70/10/10/10 train/calibration/validation/test partitions.",
        f"It includes {len(protocol.seeds)} trained models, {protocol.n_directions} paired directions per rank, and {len(paths[['seed','direction_id']].drop_duplicates())} path trajectories.",
        "",
        f"## Main result at k={k}",
        "",
        "| Method | Functional RMSE (mean ± seed SD) | Spectral reduction |",
        "|---|---:|---:|",
    ]
    for method in METHODS:
        row = at_k.loc[method]
        reduction = "—" if method in {"Full Update", "Spectral"} else f"{100*(1-spectral_rmse/row['mean_test_functional_rmse']):.2f}%"
        lines.append(
            f"| {method} | {row['mean_test_functional_rmse']:.3e} ± {row['std_over_model_seeds']:.2e} | {reduction} |"
        )
    (result_dir / "RUN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.config)
    result_dir = Path(protocol.result_dir)
    if not result_dir.is_absolute():
        result_dir = PROJECT_ROOT / result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    output_files = [
        result_dir / "direction_level_results.csv",
        result_dir / "scale_results.csv",
        result_dir / "path_results.csv",
    ]
    if any(path.exists() for path in output_files):
        raise FileExistsError(f"result directory already contains row-level output: {result_dir}")
    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(protocol.__dict__, stream, indent=2)

    frame = load_training_frame(Path(protocol.data_dir), protocol.subset, protocol.rul_cap)
    splits, y_scale = split_and_scale(frame, protocol.split_seed)
    print("split_counts=" + str({name: values[0].shape[0] for name, values in splits.items()}), flush=True)
    all_rows: list[dict] = []
    all_scale_rows: list[dict] = []
    all_path_rows: list[dict] = []
    summaries: list[dict] = []
    for seed in protocol.seeds:
        started = time.perf_counter()
        rows, scale_rows, path_rows, summary = run_seed(seed, splits, protocol, y_scale, result_dir)
        append_rows(output_files[0], list(rows[0]), rows)
        append_rows(output_files[1], list(scale_rows[0]), scale_rows)
        if path_rows:
            append_rows(output_files[2], list(path_rows[0]), path_rows)
        all_rows.extend(rows)
        all_scale_rows.extend(scale_rows)
        all_path_rows.extend(path_rows)
        summaries.append(summary)
        print(
            f"seed={seed} test_rmse={summary['base_test_rmse_rul']:.3f} "
            f"effective_rank={summary['effective_rank']:.2f} "
            f"elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    write_summary(all_rows, all_scale_rows, all_path_rows, summaries, result_dir, protocol)
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
