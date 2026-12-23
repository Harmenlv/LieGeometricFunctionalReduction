"""Strict held-out CASP regression stress test using the extended pipeline."""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import miniboone_extended as pipeline
from src.sensitivity_subspace import flatten_parameters, model_outputs


TARGET_SCALE = 1.0


class CASPNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs)


def load_raw_dataset(path: Path):
    frame = pd.read_csv(path)
    target = frame.pop("RMSD").to_numpy(dtype=np.float32)
    return frame.to_numpy(dtype=np.float32), target


def split_and_scale(features: np.ndarray, target: np.ndarray, split_seed: int):
    global TARGET_SCALE
    indices = np.arange(len(features))
    train, rest = train_test_split(indices, test_size=0.30, random_state=split_seed)
    calibration, other = train_test_split(rest, test_size=2 / 3, random_state=split_seed + 1)
    validation, test = train_test_split(other, test_size=0.50, random_state=split_seed + 2)
    partitions = {"train": train, "calibration": calibration, "validation": validation, "test": test}
    x_scaler = StandardScaler().fit(features[train])
    y_scaler = StandardScaler().fit(target[train].reshape(-1, 1))
    TARGET_SCALE = float(y_scaler.scale_[0])
    result = {}
    for name, chosen in partitions.items():
        x = torch.from_numpy(x_scaler.transform(features[chosen]).astype(np.float32))
        y = torch.from_numpy(y_scaler.transform(target[chosen].reshape(-1, 1)).astype(np.float32))
        result[name] = (x, y)
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def regression_rmse(model: nn.Module, theta: Tensor, inputs: Tensor, labels: Tensor) -> float:
    return float(torch.sqrt(nn.functional.mse_loss(model_outputs(model, theta, inputs), labels)))


def train_model(model, splits, protocol, seed: int):
    set_seed(seed)
    x_train, y_train = splits["train"]
    generator = torch.Generator().manual_seed(seed + 10_000)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=protocol.batch_size,
                        shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=protocol.learning_rate)
    best_loss, stale, best_theta = math.inf, 0, flatten_parameters(model)
    started = time.perf_counter()
    for epoch in range(protocol.epochs):
        model.train()
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(nn.functional.mse_loss(model(splits["validation"][0]), splits["validation"][1]))
        if validation_loss < best_loss - 1e-7:
            best_loss, stale, best_theta = validation_loss, 0, flatten_parameters(model)
        else:
            stale += 1
            if stale >= protocol.patience:
                break
    base_rmse = regression_rmse(model, best_theta, *splits["test"])
    return best_theta, {
        "epochs_run": epoch + 1,
        "best_validation_mse": best_loss,
        "base_test_accuracy": base_rmse,
        "base_test_rmse_standardized": base_rmse,
        "base_test_rmse_rmsd_units": base_rmse * TARGET_SCALE,
        "training_seconds": time.perf_counter() - started,
    }


def summarize(rows, summaries, result_dir: Path, protocol):
    pipeline._casp_original_summarize(rows, summaries, result_dir, protocol)
    renames = {
        "miniboone_extended_main.png": "casp_extended_main.png",
        "miniboone_extended_main.pdf": "casp_extended_main.pdf",
        "miniboone_spectrum_stability.png": "casp_spectrum_stability.png",
        "miniboone_spectrum_stability.pdf": "casp_spectrum_stability.pdf",
    }
    for source, destination in renames.items():
        source_path = result_dir / source
        if source_path.exists():
            source_path.replace(result_dir / destination)


pipeline.MiniBooNENet = CASPNet
pipeline.load_raw_dataset = load_raw_dataset
pipeline.split_and_scale = split_and_scale
pipeline.set_seed = set_seed
pipeline.train_model = train_model
pipeline.accuracy_from_theta = regression_rmse
pipeline._casp_original_summarize = pipeline.summarize
pipeline.summarize = summarize


if __name__ == "__main__":
    pipeline.main()
