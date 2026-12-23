"""Extended held-out MiniBooNE comparison with practical update baselines.

The experiment keeps the controlled isotropic-update protocol, but separates
subspace dimension from payload accounting. Layerwise SVD uses globally selected
per-layer SVD atoms; its factor payload is recorded rather than equated with k.
"""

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
import torch
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.miniboone_controlled import (
    MiniBooNENet,
    accuracy_from_theta,
    append_rows,
    deterministic_subset,
    jacobian_energy,
    load_raw_dataset,
    set_seed,
    split_and_scale,
    structured_basis,
    svd_sensitivity_basis,
    train_model,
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
    basis_amortization_updates: int
    bootstrap_repetitions: int
    calibration_ablation_sizes: list[int]
    calibration_ablation_seed_limit: int
    calibration_ablation_directions: int
    path_enabled: bool
    path_scales: list[float]
    path_steps: int
    path_measure_size: int
    path_directions_per_seed: int
    path_seed_limit: int | None = None


def load_protocol(path: Path) -> Protocol:
    with path.open("r", encoding="utf-8") as stream:
        return Protocol(**json.load(stream))


def topk_magnitude(delta: Tensor, k: int) -> Tensor:
    indices = torch.topk(delta.abs(), k=min(k, delta.numel())).indices
    result = torch.zeros_like(delta)
    result[indices] = delta[indices]
    return result


def random_basis(parameter_count: int, max_k: int, seed: int, dtype: torch.dtype) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(parameter_count, max_k, generator=generator, dtype=dtype)
    basis, _ = torch.linalg.qr(gaussian, mode="reduced")
    return basis


def layerwise_svd_atoms(model: MiniBooNENet, delta: Tensor) -> list[dict]:
    """Return update-adaptive matrix SVD atoms and scalar bias atoms."""
    atoms: list[dict] = []
    offset = 0
    for name, parameter in model.named_parameters():
        size = parameter.numel()
        block = delta[offset:offset + size].reshape(parameter.shape)
        if parameter.ndim == 2:
            u, s, vh = torch.linalg.svd(block, full_matrices=False)
            rows, columns = parameter.shape
            for index in range(s.numel()):
                component = s[index] * torch.outer(u[:, index], vh[index])
                atoms.append({
                    "energy": float(s[index].square()),
                    "offset": offset,
                    "size": size,
                    "component": component.reshape(-1),
                    "payload_bytes": 4 * (rows + columns + 1) + 4,
                    "name": f"{name}:rank{index + 1}",
                })
        else:
            for index, value in enumerate(block.reshape(-1)):
                component = torch.zeros(size, dtype=delta.dtype)
                component[index] = value
                atoms.append({
                    "energy": float(value.square()),
                    "offset": offset,
                    "size": size,
                    "component": component,
                    "payload_bytes": 8,
                    "name": f"{name}:coord{index}",
                })
        offset += size
    atoms.sort(key=lambda atom: atom["energy"], reverse=True)
    return atoms


def layerwise_svd_projection(delta: Tensor, atoms: list[dict], k: int) -> tuple[Tensor, int]:
    projected = torch.zeros_like(delta)
    payload = 0
    for atom in atoms[:k]:
        start = atom["offset"]
        projected[start:start + atom["size"]] += atom["component"]
        payload += int(atom["payload_bytes"])
    return projected, payload


def payload_record(method: str, k: int, parameter_count: int, svd_bytes: int, amortization: int) -> dict:
    full_bytes = 4 * parameter_count
    if method == "Full Update":
        coefficient_bytes, basis_bytes, amortized = full_bytes, 0, full_bytes
    elif method == "Top-k Magnitude":
        index_bytes = max(1, math.ceil(math.log2(parameter_count) / 8))
        coefficient_bytes, basis_bytes = k * (4 + index_bytes), 0
        amortized = coefficient_bytes
    elif method == "Layerwise SVD":
        coefficient_bytes, basis_bytes, amortized = svd_bytes, 0, svd_bytes
    elif method == "Random Subspace":
        coefficient_bytes, basis_bytes = 4 * k, 4
        amortized = coefficient_bytes + basis_bytes / amortization
    else:
        coefficient_bytes, basis_bytes = 4 * k, 4 * parameter_count * k
        amortized = coefficient_bytes + basis_bytes / amortization
    return {
        "coefficient_payload_bytes": coefficient_bytes,
        "basis_payload_bytes": basis_bytes,
        "amortized_payload_bytes": amortized,
        "amortized_payload_ratio": amortized / full_bytes,
    }


def bootstrap_interval(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def summarize(rows: list[dict], summaries: list[dict], result_dir: Path, protocol: Protocol) -> None:
    with (result_dir / "seed_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = sorted({key for row in summaries for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    aggregate: list[dict] = []
    paired: list[dict] = []
    k_values = protocol.k_values
    plotted_methods = [method for method in METHODS if method != "Full Update"]
    for method in METHODS:
        for k in k_values:
            selected = [row for row in rows if row["method"] == method and row["k"] == k]
            seed_means = np.asarray([
                np.mean([row["test_functional_rmse"] for row in selected if row["seed"] == seed])
                for seed in protocol.seeds
            ])
            residual_seed_means = np.asarray([
                np.mean([row["test_residual_energy"] for row in selected if row["seed"] == seed])
                for seed in protocol.seeds
            ])
            aggregate.append({
                "method": method,
                "k": k,
                "mean_test_functional_rmse": seed_means.mean(),
                "std_over_model_seeds": seed_means.std(ddof=1),
                "mean_test_residual_energy": residual_seed_means.mean(),
                "std_test_residual_energy": residual_seed_means.std(ddof=1),
                "mean_amortized_payload_bytes": np.mean([row["amortized_payload_bytes"] for row in selected]),
                "mean_amortized_payload_ratio": np.mean([row["amortized_payload_ratio"] for row in selected]),
                "n_model_seeds": len(seed_means),
                "directions_per_seed": protocol.n_directions,
            })
            if method not in {"Spectral", "Full Update"}:
                spectral = [row for row in rows if row["method"] == "Spectral" and row["k"] == k]
                differences = []
                wins = 0
                for seed in protocol.seeds:
                    method_seed = [row for row in selected if row["seed"] == seed]
                    spectral_seed = [row for row in spectral if row["seed"] == seed]
                    direction_differences = np.asarray([
                        m["test_functional_rmse"] - s["test_functional_rmse"]
                        for m, s in zip(method_seed, spectral_seed)
                    ])
                    differences.append(direction_differences.mean())
                    wins += int((direction_differences > 0).sum())
                differences = np.asarray(differences)
                low, high = bootstrap_interval(differences, protocol.bootstrap_repetitions, 8000 + k)
                paired.append({
                    "comparator": method,
                    "k": k,
                    "mean_comparator_minus_spectral": differences.mean(),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                    "spectral_direction_wins": wins,
                    "n_paired_directions": len(selected),
                })

    for name, data in (("aggregate_by_seed.csv", aggregate), ("paired_statistics.csv", paired)):
        with (result_dir / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    colors = {
        "Spectral": "tab:blue",
        "Lie-Structured": "tab:orange",
        "Top-k Magnitude": "tab:green",
        "Layerwise SVD": "tab:purple",
        "Random Subspace": "tab:red",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for method in plotted_methods:
        method_rows = [row for row in aggregate if row["method"] == method]
        functional_means = np.asarray([row["mean_test_functional_rmse"] for row in method_rows])
        functional_stds = np.asarray([row["std_over_model_seeds"] for row in method_rows])
        residual_means = np.asarray([row["mean_test_residual_energy"] for row in method_rows])
        residual_stds = np.asarray([row["std_test_residual_energy"] for row in method_rows])
        color = colors[method]
        axes[0].plot(k_values, 1e6 * residual_means, marker="o", lw=2, label=method, color=color)
        axes[0].fill_between(k_values, 1e6 * np.maximum(residual_means - residual_stds, 0), 1e6 * (residual_means + residual_stds), color=color, alpha=0.12)
        axes[1].plot(k_values, functional_means, marker="o", lw=2, label=method, color=color)
        axes[1].fill_between(k_values, np.maximum(functional_means - functional_stds, 0), functional_means + functional_stds, color=color, alpha=0.12)
    axes[0].set_title(r"$\mathbf{(a)}$ Held-out residual sensitivity", loc="left", y=1.02, pad=7, fontweight="normal")
    axes[0].set_ylabel(r"Residual sensitivity energy ($\times10^{-6}$)")
    axes[1].set_title(r"$\mathbf{(b)}$ Held-out functional discrepancy", loc="left", y=1.02, pad=7, fontweight="normal")
    axes[1].set_ylabel("Held-out functional RMSE")
    for axis in axes:
        axis.set_xlabel("Retained dimension, $k$")
        axis.set_xticks(k_values)
        axis.grid(alpha=0.23)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[1].legend(frameon=True, framealpha=0.92, edgecolor="0.85", fontsize=8.3, loc="center right")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.15, top=0.90, wspace=0.28)
    fig.savefig(result_dir / "miniboone_extended_main.png", dpi=300, bbox_inches="tight")
    fig.savefig(result_dir / "miniboone_extended_main.pdf", bbox_inches="tight")
    plt.close(fig)

    ablation_path = result_dir / "calibration_ablation.csv"
    if ablation_path.exists():
        with ablation_path.open("r", encoding="utf-8") as stream:
            ablation = list(csv.DictReader(stream))
        sizes = sorted({int(row["calibration_size"]) for row in ablation})
        ablation_seeds = sorted({int(row["seed"]) for row in ablation})
        functional_means, functional_sds = [], []
        ratio_means, ratio_sds = [], []
        for size in sizes:
            functional_by_seed, ratio_by_seed = [], []
            for seed in ablation_seeds:
                chosen = [
                    row for row in ablation
                    if int(row["calibration_size"]) == size and int(row["seed"]) == seed
                ]
                functional_by_seed.append(
                    np.mean([float(row["test_functional_rmse"]) for row in chosen])
                )
                ratio_by_seed.append(
                    np.mean([float(row["test_residual_energy"]) for row in chosen]) /
                    np.mean([float(row["calibration_residual_energy"]) for row in chosen])
                )
            functional_means.append(np.mean(functional_by_seed))
            functional_sds.append(np.std(functional_by_seed, ddof=1))
            ratio_means.append(np.mean(ratio_by_seed))
            ratio_sds.append(np.std(ratio_by_seed, ddof=1))

        rho_by_k = np.asarray([
            [float(row[f"rho_{k}"]) for row in summaries] for k in k_values
        ])
        rho_means = rho_by_k.mean(axis=1)
        rho_sds = rho_by_k.std(axis=1, ddof=1)
        effective_rank = np.asarray([float(row["effective_rank"]) for row in summaries])

        fig = plt.figure(figsize=(11.4, 4.7), dpi=150)
        grid = fig.add_gridspec(2, 2, width_ratios=(1.12, 1.0), hspace=0.18, wspace=0.34)
        ax_spectrum = fig.add_subplot(grid[:, 0])
        ax_rmse = fig.add_subplot(grid[0, 1])
        ax_transfer = fig.add_subplot(grid[1, 1], sharex=ax_rmse)

        ax_spectrum.plot(k_values, rho_means, marker="o", lw=2.2, color="#1f77b4")
        ax_spectrum.fill_between(
            k_values, np.maximum(0.0, rho_means - rho_sds),
            np.minimum(1.0, rho_means + rho_sds), color="#1f77b4", alpha=0.16,
            label=r"mean $\pm$ seed SD",
        )
        for level in (0.8, 0.9, 0.95):
            ax_spectrum.axhline(level, color="0.72", lw=0.8, ls="--", zorder=0)
        k5_index = k_values.index(5)
        ax_spectrum.annotate(
            rf"$\rho_5={rho_means[k5_index]:.3f}$" + "\n" +
            rf"$r_{{\rm eff}}={effective_rank.mean():.2f}\pm{effective_rank.std(ddof=1):.2f}$",
            xy=(5, rho_means[k5_index]), xytext=(8.0, 0.70),
            arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0),
            fontsize=9.5, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.75"),
        )
        ax_spectrum.set_xlabel("Projection dimension, $k$")
        ax_spectrum.set_ylabel(r"Cumulative sensitivity energy, $\rho_k$")
        ax_spectrum.set_xticks(k_values)
        ax_spectrum.set_ylim(0.2, 1.01)
        ax_spectrum.set_title("(a) Sensitivity-spectrum concentration", loc="left", fontweight="semibold")
        ax_spectrum.legend(frameon=False, loc="lower right", fontsize=9)

        rmse_scaled = 1e3 * np.asarray(functional_means)
        rmse_sd_scaled = 1e3 * np.asarray(functional_sds)
        ax_rmse.errorbar(
            sizes, rmse_scaled, yerr=rmse_sd_scaled, marker="o", ms=5.5,
            lw=2.0, capsize=3, color="#1f77b4",
        )
        ax_rmse.set_ylabel(r"Held-out RMSE ($\times10^{-3}$)")
        ax_rmse.set_title(
            rf"(b) Finite-sample stability at $k=5$ ($n={len(ablation_seeds)}$ seeds)",
            loc="left", fontweight="semibold",
        )
        ax_rmse.tick_params(axis="x", labelbottom=False)

        ax_transfer.errorbar(
            sizes, ratio_means, yerr=ratio_sds, marker="s", ms=5.2,
            lw=2.0, capsize=3, color="#d62728",
        )
        ax_transfer.axhline(1.0, color="0.35", lw=1.1, ls="--", label="ideal transfer")
        ax_transfer.set_xlabel(r"Calibration samples, $N_{\rm cal}$")
        ax_transfer.set_ylabel("Test/calibration\nresidual ratio")
        ax_transfer.set_xticks(sizes)
        ax_transfer.legend(frameon=False, fontsize=8.5, loc="upper right")

        for axis in (ax_spectrum, ax_rmse, ax_transfer):
            axis.grid(alpha=0.22, lw=0.8)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.91)
        fig.savefig(result_dir / "miniboone_spectrum_stability.png", dpi=300, bbox_inches="tight")
        fig.savefig(result_dir / "miniboone_spectrum_stability.pdf", bbox_inches="tight")
        plt.close(fig)


def run_seed(seed: int, splits: dict, protocol: Protocol, result_dir: Path) -> tuple[list[dict], list[dict], list[dict], dict]:
    set_seed(seed)
    model = MiniBooNENet(splits["train"][0].shape[1], protocol.hidden_dim)
    theta0, training_metrics = train_model(model, splits, protocol, seed)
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
    effective_rank = float(eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(1e-12))
    summary = {
        "seed": seed,
        **training_metrics,
        "parameter_count": theta0.numel(),
        "basis_seconds": basis_seconds,
        "effective_rank": effective_rank,
        **{f"rho_{k}": float(cumulative[min(k, cumulative.numel()) - 1]) for k in protocol.k_values},
    }

    rows: list[dict] = []
    x_test_full, y_test_full = splits["test"]
    max_k = max(20, max(protocol.k_values))
    for direction_id in range(protocol.n_directions):
        generator = torch.Generator().manual_seed(100_000 * seed + direction_id)
        delta = torch.randn(theta0.numel(), generator=generator)
        delta = delta / delta.norm().clamp_min(1e-12) * protocol.delta_norm
        theta_full = theta0 + delta
        full_accuracy = accuracy_from_theta(model, theta_full, x_test_full, y_test_full)
        random_vectors = random_basis(theta0.numel(), max_k, 20_000_000 + 100_000 * seed + direction_id, delta.dtype)
        svd_atoms = layerwise_svd_atoms(model, delta)
        for k in protocol.k_values:
            svd_projected, svd_bytes = layerwise_svd_projection(delta, svd_atoms, k)
            projections = OrderedDict({
                "Full Update": delta,
                "Top-k Magnitude": topk_magnitude(delta, k),
                "Layerwise SVD": svd_projected,
                "Random Subspace": project_update(delta, random_vectors[:, :k]),
                "Spectral": project_update(delta, spectral_vectors[:, :k]),
                "Lie-Structured": project_update(delta, lie_vectors[:, :k]),
            })
            for method, projected in projections.items():
                residual = delta - projected
                payload = payload_record(method, k, theta0.numel(), svd_bytes, protocol.basis_amortization_updates)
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
                    "test_functional_rmse": float(functional_rmse(model, theta_full, theta0 + projected, x_test_measure)),
                    "full_update_test_accuracy": full_accuracy,
                    "projected_update_test_accuracy": accuracy_from_theta(model, theta0 + projected, x_test_full, y_test_full),
                })

    ablation_rows: list[dict] = []
    if protocol.seeds.index(seed) < protocol.calibration_ablation_seed_limit:
        for calibration_size in protocol.calibration_ablation_sizes:
            j_small = j_cal[:calibration_size]
            vectors, _ = svd_sensitivity_basis(j_small)
            k = min(5, vectors.shape[1])
            for direction_id in range(protocol.calibration_ablation_directions):
                generator = torch.Generator().manual_seed(300_000 * seed + direction_id)
                delta = torch.randn(theta0.numel(), generator=generator)
                delta = delta / delta.norm().clamp_min(1e-12) * protocol.delta_norm
                projected = project_update(delta, vectors[:, :k])
                residual = delta - projected
                ablation_rows.append({
                    "seed": seed,
                    "direction_id": direction_id,
                    "calibration_size": calibration_size,
                    "k": k,
                    "test_functional_rmse": float(functional_rmse(model, theta0 + delta, theta0 + projected, x_test_measure)),
                    "calibration_residual_energy": jacobian_energy(j_small, residual),
                    "test_residual_energy": jacobian_energy(j_test, residual),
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
                    projected = project_update(delta, spectral_vectors[:, :5])
                    residual = delta - projected
                    theta_full, theta_projected = theta0 + delta, theta0 + projected
                    path_rows.append({
                        "seed": seed,
                        "direction_id": direction_id,
                        "sign": sign,
                        "k": 5,
                        "relative_scale": scale,
                        "scale": float(delta.norm()),
                        "base_linear_error": math.sqrt(max(jacobian_energy(j_base, residual), 0.0)),
                        "held_out_functional_rmse": float(functional_rmse(model, theta_full, theta_projected, x_path)),
                        "held_out_path_length": float(path_length(model, theta_projected, theta_full, x_path, protocol.path_steps)),
                    })
    return rows, ablation_rows, path_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.config)
    result_dir = Path(protocol.result_dir)
    if not result_dir.is_absolute():
        result_dir = PROJECT_ROOT / result_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    row_files = [result_dir / name for name in ("direction_level_results.csv", "calibration_ablation.csv", "path_results.csv")]
    if any(path.exists() for path in row_files):
        raise FileExistsError(f"result directory already contains row-level output: {result_dir}")
    with (result_dir / "resolved_protocol.json").open("w", encoding="utf-8") as stream:
        json.dump(protocol.__dict__, stream, indent=2)

    features, labels = load_raw_dataset(Path(protocol.data_path))
    splits = split_and_scale(features, labels, protocol.split_seed)
    print("split_counts=" + str({name: values[0].shape[0] for name, values in splits.items()}), flush=True)
    all_rows: list[dict] = []
    summaries: list[dict] = []
    for seed in protocol.seeds:
        started = time.perf_counter()
        rows, ablation, paths, summary = run_seed(seed, splits, protocol, result_dir)
        append_rows(row_files[0], list(rows[0]), rows)
        if ablation:
            append_rows(row_files[1], list(ablation[0]), ablation)
        if paths:
            append_rows(row_files[2], list(paths[0]), paths)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"seed={seed} accuracy={summary['base_test_accuracy']:.4f} "
            f"effective_rank={summary['effective_rank']:.2f} elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    summarize(all_rows, summaries, result_dir, protocol)
    print(f"completed result_dir={result_dir}", flush=True)


if __name__ == "__main__":
    main()
