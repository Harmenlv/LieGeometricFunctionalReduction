# Input data

Obtain each dataset from its provider and follow its terms. Do not commit downloaded data or training outputs.

| Dataset | Expected location |
|---|---|
| [C-MAPSS](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/) | classical/data/CMAPSSData/train_FD004.txt |
| [MiniBooNE](https://doi.org/10.24432/C5QC87) | classical/data/MiniBooNE_PID.txt and updates/MiniBooNE_PID.txt |
| [CASP](https://doi.org/10.24432/C5QW3H) | classical/data/CASP.csv |
| [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) | updates/cifar-10-batches-py/ from the Python archive |

Keep the original row order. The small-network configuration files control splits, seeds and preprocessing. The GPU scaling study uses updates/split.npz and the ten MiniBooNE theta_seed_*.pt files from classical/results/miniboone_v3/. Copy the ten files into updates/model_bases/ and copy theta_seed_0.pt into updates/ as well. The reporting workflow uses aggregated and per-record measurements only.
