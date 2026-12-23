"""Create the two publication figures for one v3 dataset result directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "Top-k Magnitude": "#2ca02c",
    "Layerwise SVD": "#9467bd",
    "Random Subspace": "#d62728",
    "Spectral": "#1f77b4",
    "Lie-Structured": "#ff7f0e",
}
METHODS = list(COLORS)
DISPLAY_NAMES = {
    "casp": "CASP protein-structure regression",
    "cmapss": "NASA C-MAPSS FD004",
    "miniboone": "MiniBooNE",
}


def _style(axis: plt.Axes) -> None:
    axis.grid(True, which="major", alpha=0.22)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def plot_rank(result_dir: Path, slug: str) -> None:
    frame = pd.read_csv(result_dir / "aggregate_by_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=160)
    for method in METHODS:
        chosen = frame[frame["method"] == method].sort_values("k")
        if chosen.empty:
            continue
        axes[0].plot(
            chosen["k"], chosen["mean_test_residual_energy"], marker="o",
            lw=2, color=COLORS[method], label=method,
        )
        axes[0].fill_between(
            chosen["k"],
            np.maximum(chosen["mean_test_residual_energy"] - chosen["std_test_residual_energy"], 0),
            chosen["mean_test_residual_energy"] + chosen["std_test_residual_energy"],
            color=COLORS[method], alpha=0.12,
        )
        axes[1].plot(
            chosen["k"], chosen["mean_test_functional_rmse"], marker="o",
            lw=2, color=COLORS[method], label=method,
        )
        axes[1].fill_between(
            chosen["k"],
            np.maximum(chosen["mean_test_functional_rmse"] - chosen["std_over_model_seeds"], 0),
            chosen["mean_test_functional_rmse"] + chosen["std_over_model_seeds"],
            color=COLORS[method], alpha=0.12,
        )
    axes[0].set_title(r"$\mathbf{(a)}$ Held-out residual sensitivity", loc="left", pad=8)
    axes[1].set_title(r"$\mathbf{(b)}$ Held-out functional discrepancy", loc="left", pad=8)
    axes[0].set_ylabel("Residual sensitivity energy")
    axes[1].set_ylabel("Held-out functional RMSE")
    ticks = sorted(frame["k"].unique())
    for axis in axes:
        axis.set_xlabel(r"Retained dimension, $k$")
        axis.set_xticks(ticks)
        _style(axis)
    fig.suptitle(DISPLAY_NAMES[slug], y=1.01, fontsize=12)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.025),
        frameon=True, framealpha=0.94, edgecolor="0.85", fontsize=8.2,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(result_dir / f"{slug}_rank_comparison.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _seed_summary(frame: pd.DataFrame, scale_column: str, value: str) -> pd.DataFrame:
    per_seed = frame.groupby(["seed", scale_column], as_index=False)[value].mean()
    return per_seed.groupby(scale_column)[value].agg(["mean", "std"]).reset_index()


def plot_local_to_global(result_dir: Path, slug: str) -> None:
    frame = pd.read_csv(result_dir / "path_results.csv")
    scale_column = "relative_scale" if "relative_scale" in frame else "scale"
    series = (
        ("held_out_functional_rmse", "Real functional error", "#1f77b4", "o"),
        ("base_linear_error", "Local linear approximation", "#ff7f0e", "s"),
        ("held_out_path_length", "Sensitivity path length", "#2ca02c", "^"),
    )
    fig, axis = plt.subplots(figsize=(6.5, 4.6), dpi=160)
    for value, label, color, marker in series:
        chosen = _seed_summary(frame, scale_column, value).sort_values(scale_column)
        axis.plot(chosen[scale_column], chosen["mean"], marker=marker, lw=2, color=color, label=label)
        if chosen["std"].notna().any():
            lower = np.maximum(chosen["mean"] - chosen["std"].fillna(0), 0)
            upper = chosen["mean"] + chosen["std"].fillna(0)
            axis.fill_between(chosen[scale_column], lower, upper, color=color, alpha=0.12)
    axis.set_xscale("log")
    axis.set_xlabel(r"Relative perturbation scale, $\|\delta\|_2/\|\theta\|_2$")
    axis.set_ylabel("Held-out functional error")
    axis.set_title(f"{DISPLAY_NAMES[slug]}: local-to-global validation", pad=9)
    axis.legend(frameon=True, framealpha=0.94, edgecolor="0.85", fontsize=8.5)
    _style(axis)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(result_dir / f"{slug}_local_to_global.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_diagnostics(result_dir: Path) -> None:
    paths = pd.read_csv(result_dir / "path_results.csv")
    paths["path_slack"] = paths["held_out_path_length"] - paths["held_out_functional_rmse"]
    tolerance = np.maximum(1e-7, 1e-3 * paths["held_out_functional_rmse"].to_numpy())
    summary = pd.DataFrame([{
        "path_points": len(paths),
        "minimum_path_slack": paths["path_slack"].min(),
        "raw_negative_path_slack_points": int((paths["path_slack"] < 0).sum()),
        "path_bound_violations_beyond_numerical_tolerance": int(
            (paths["path_slack"].to_numpy() < -tolerance).sum()
        ),
        "maximum_relative_linear_error": (
            (paths["base_linear_error"] / paths["held_out_functional_rmse"].clip(lower=1e-15) - 1).abs().max()
        ),
    }])
    summary.to_csv(result_dir / "figure_diagnostics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(DISPLAY_NAMES), required=True)
    args = parser.parse_args()
    plot_rank(args.result_dir, args.dataset)
    plot_local_to_global(args.result_dir, args.dataset)
    write_diagnostics(args.result_dir)
    print(f"figures completed for {args.dataset}: {args.result_dir}", flush=True)


if __name__ == "__main__":
    main()
