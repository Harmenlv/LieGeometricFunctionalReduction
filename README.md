
This repository implements a unified sensitivity-based framework for functional model reduction. It studies how to retain a low-dimensional set of parameter-update directions while preserving the responses of classical neural networks and quantum systems.

```
@article{Deng2026LieGeometric,   
author  = {Deng, X. and Qian, Z. and Shao, H. and Wang, F. and Jiang, Y.},   
title   = {Lie-Geometric Functional Model Reduction via Sensitivity Subspace Projection},   
journal = {NEUCOM},   
year    = {2026},   
note    = {Revision submitted} 
} 
```

The framework contains three complementary components:

- **Spectral**: selects the leading eigenspace of the functional sensitivity Gram operator.
- **LR-Spectral**: represents and reuses selected sensitivity directions through low-rank/shared-basis compression.
- **Lie-Spectral**: restricts candidate directions to those accessible under a dynamical Lie-algebra constraint before spectral selection.

The repository includes core implementations, experiment scripts, frozen numerical records used by the paper-figure workflow, verification scripts, and data-preparation instructions.

---

## Repository at a glance

| Directory / file | Description |
|---|---|
| `classical/` | Functional differentials, sensitivity operators, spectral projection, and classical benchmark experiments |
| `updates/` | ResNet-18 update collection, shared-basis construction, LR-Spectral, PCA, and storage/solver comparisons |
| `quantum/` | Quantum-generator sensitivity projection, phase/fidelity experiments, and VQE-related checks |
| `exchange/` | Exchange-interaction generators, symmetry controls, and constrained quantum optimization |
| `quantum_geometry/` | Shared response spectra, direct restricted calculations, circuit checks, and quantum-geometric validation |
| `random_baseline/` | Random-subspace baseline generation and archived draws |
| `figure_scripts/` | Scripts for generating the manuscript and supplementary numerical figures and tables |
| `figure_scripts/data/` | Frozen numerical inputs used by the reporting/figure-generation workflow |
| `inputs/` | Aggregated benchmark-level numerical records used by `check_results.py` (not raw source datasets) |
| `check_package.py` | End-to-end portable verification of the archived numerical package |
| `check_results.py` | Consistency checks for reported numerical records |
| `DATA.md` | Instructions for obtaining external datasets and preparing GPU experiment inputs |

---

## Quick start: verify the released package

The portable verification workflow checks the archived numerical records and core implementations, runs the available tests, and rebuilds the numerical exhibits. It does **not** retrain the neural networks or regenerate the large GPU trajectories.

### 1. Environment

Python 3.12 is recommended. Create and activate a virtual environment, then install the lightweight reporting dependencies:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The classical core checks use PyTorch. Install a PyTorch build compatible with your operating system and hardware by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 2. Run the package check

From the repository root:

```bash
python check_package.py
```

The check stages a temporary copy of the repository, verifies the archived numerical records, checks the quantum-geometry implementation and exchange algebra, runs the classical core checks, and rebuilds **13 LaTeX tables and 9 numerical figures**. Generated files are written only in the temporary working copy during this check.

If PyTorch is installed in a different Python environment, set `TORCH_PYTHON` to that interpreter before running the command:

```bash
# Linux / macOS
TORCH_PYTHON=/path/to/python python check_package.py

# Windows PowerShell
$env:TORCH_PYTHON = "C:\path\to\python.exe"
python check_package.py
```

### 3. Keep generated exhibits

To write the generated tables and figures into the repository's `tables/` and `figures/` directories, run:

```bash
python check_results.py
python figure_scripts/controls.py
python figure_scripts/supplement.py
python figure_scripts/draw.py
python figure_scripts/rank_sweep.py
```

Run these commands from the repository root. The plotting scripts use the frozen records in `figure_scripts/data/` and do not require CUDA.

---

## Core methods and implementation map

### Spectral sensitivity projection

The main classical implementation is:

```text
classical/src/sensitivity_subspace.py
```

It provides the functional-differential and sensitivity-operator machinery used to construct a low-dimensional projection from the leading eigendirections of the empirical sensitivity Gram operator. The implementation also contains projection and residual-sensitivity diagnostics.

Relevant experiments and tests:

```text
classical/experiments/
classical/tests/test_sensitivity_subspace.py
classical/configs/
```

### LR-Spectral and shared update representations

The update-compression workflow is organized around:

```text
updates/basis.py
updates/measure.py
updates/sweep.py
updates/compression/
updates/model_bases/
updates/mixtures/
```

These modules cover shared-basis construction, update encoding and reconstruction, rank/budget sweeps, low-rank and PCA comparisons, and solver/storage measurements.

The large-scale training and update-trajectory workflow requires separately prepared data and model inputs. See `DATA.md` before running it.

### Lie-Spectral and quantum experiments

The quantum and Lie-constrained implementations are separated by experiment:

```text
quantum/
exchange/
quantum_geometry/
```

- `quantum/` contains generator-space sensitivity and projection experiments.
- `exchange/` contains exchange-interaction generators, symmetry controls, and constrained optimization experiments.
- `quantum_geometry/` contains shared response-spectrum calculations, direct restricted calculations, circuit checks, and timing/consistency checks.

The three-edge exchange-control algebra and the two-edge circuit use different generator sets; they should not be treated as the same experiment.

---

## Reproducing the experiments

The portable package check and figure-generation workflow are the recommended first steps. Full experiment reruns have additional data, memory, and hardware requirements.

### Classical benchmarks

The benchmark scripts and their configurations are in `classical/experiments/` and `classical/configs/`. After obtaining and preparing the source datasets as described in `DATA.md`, run from the `classical/` directory:

```bash
python experiments/cmapss_extended.py --config configs/cmapss_full.json
python experiments/miniboone_extended.py --config configs/miniboone_full.json
python experiments/casp_extended.py --config configs/casp_full.json
python experiments/small.py
python experiments/quadrature.py
```

The ablation scripts use the corresponding JSON configuration files in `classical/configs/`.

### Quantum experiments

Run the following from the repository root:

```bash
(cd quantum && python run.py && python vqe.py && python report.py)
(cd exchange && python run.py && python extra.py && python controls.py && python stats.py)

cd quantum_geometry
python exact.py
python src/main.py
python src/shared.py
python src/direct_shared.py
python src/checks.py
python src/wall.py
python src/summary.py
python -m pytest -q tests
```

The scripts may create local result directories. Check the relevant protocol files before changing seeds, generator sets, or numerical settings.

### GPU-based update experiments

The original GPU experiments were run with an **NVIDIA RTX 3090**, **PyTorch 2.8**, and **CUDA 12.8**. A compatible `torchvision` build is also required. These experiments are resource-intensive and are not part of the portable package check.

The MiniBooNE update workflow requires prepared weights and trajectories. The 1,000 FP32 trajectory tensors alone require approximately **44.7 GB** of storage, and the explicit calibration Jacobian requires approximately **28.61 GB** of host RAM. Additional space is needed for references, basis caches, and outputs.

See `DATA.md` for the required data locations and preparation steps. From `updates/`, the main workflow is:

```bash
export PYTHONPATH=.:compression

for s in 0 1 2 3 4; do
    python train.py --seed "$s" || exit 1
done

python mini.py
python model_bases/fit_extra.py
python sweep.py small medium large res
python mixtures/cache_mix.py
python mixtures/mixture.py
python trajectories.py
python measure.py

for name in enhance shared long budget fast pca_history solver_cost; do
    python compression/$name.py || exit 1
done

(cd compression && python summarize.py)
```

The GPU workflow may overwrite or reject existing output directories. Use a fresh working copy and inspect the scripts/configurations before launching a full run.

---

## Data and reproducibility notes

- `figure_scripts/data/` contains frozen numerical records used to generate the manuscript figures and tables. These records allow the reporting workflow to run without retraining the models.
- `inputs/` contains aggregated numerical records used by the consistency checker; it does not contain the original C-MAPSS, MiniBooNE, or CASP source datasets.
- Raw external datasets should be obtained from their respective providers and used under the providers' terms. Do not add downloaded source datasets, trained checkpoints, large parameter tensors, or machine-specific outputs to this repository.
- Dataset locations and preparation instructions are documented in [`DATA.md`](DATA.md).
- Recomputed experiment outputs do not automatically replace the frozen records used in the paper's reporting workflow.
- Numerical timings and some trajectories may vary with hardware, BLAS libraries, software versions, and numerical tie-breaking.

---

## Citation

If you use this code or build on the methods in your research, please cite the associated work:

> Xing Deng, Zheng Qian, Haijian Shao, Fei Wang, and Yingtao Jiang, “Lie-Geometric Functional Model Reduction via Sensitivity Subspace Projection.”

Please use the final published bibliographic information and DOI when they become available. If the manuscript is still under review or has not yet been assigned a DOI, do not invent publication metadata.

If you find this project useful in your research, I would greatly appreciate it if you cite my related publications. Thank you for your support and citations!

## Academic Homepage

For publications, citations, and research updates, please visit my Google Scholar profile:

[Google Scholar – Haijian Shao](https://scholar.google.com/citations?user=d3mvChQAAAAJ&hl=en)

---

## Contact

For questions about the research code or scientific methodology, please contact the corresponding author listed in the manuscript.

---

❤️ Have a nice day! (English)

🌸 素敵な一日を！ (Japanese)

✨ Bonne journée ! (French)

😊 ¡Que tengas un buen día! (Spanish)

🌿 Einen schönen Tag noch! (German)

☕ 좋은 하루 보내세요! (Korean)

🚀 Желаю хорошего дня! (Russian)

## 🍃 愿你此行如风，自有繁花相送。 (Chinese)
