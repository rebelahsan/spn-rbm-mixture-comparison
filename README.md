# Matched-Capacity Comparison of Generative Models on Binarized Image Data

Code for:

**Restricted Boltzmann Machines, Bernoulli Mixtures and Sum-Product Networks: A Matched-Capacity Comparison on Binarized Image Data**  
Mo Ahsan Ahmad, Syed Ejaz Ahmed. *Stats* **2026**, *9*(4), 84.  
https://doi.org/10.3390/stats9040084

## Overview

Sum-product networks, mixtures of Bernoullis, and a restricted Boltzmann machine
compared on binarized Fashion-MNIST and MNIST under identical preprocessing,
identical data splits, and matched parameter counts (628,000–707,664), with every
model evaluated by test log-likelihood on a common scale.

The sum-product network and the mixtures return exact likelihoods. The restricted
Boltzmann machine has an exact per-example free energy but requires annealed
importance sampling for its partition function, reported here with the effective
sample size of the importance weights and a convergence study.

Two sum-product networks are compared that are identical in parameter count, node
counts, depth, optimizer, learning rate and random seed, and differ only in which
pixels are assigned to which leaf region.

## Files

| File | Purpose |
|---|---|
| `fmnist_data.py` | Data loading, binarization at 0.5, fixed 54,000 / 6,000 / 10,000 split |
| `bm_rbm.py` | Restricted Boltzmann machine and fully connected Boltzmann machine |
| `spn.py` | Sum-product network, random and spatial region graphs |
| `ais.py` | Annealed importance sampling, with exact enumeration for validation |
| `baselines.py` | Independent Bernoulli and mixture of Bernoullis, fitted by EM |
| `train_bm_rbm.py` | RBM / BM training, persistent contrastive divergence with k = 20 |
| `train_spn.py` | Sum-product network training, Adam, 300 epochs |
| `verify_bm_rbm.py` | Validates the RBM / BM code against exhaustive enumeration |
| `verify_spn.py` | Validates the network's normalization and exact marginals |
| `make_figures.py` | Regenerates network figures and metrics from a checkpoint |
| `regen_figures.py` | Completion figures at 300 dpi |
| `plot_spn.py` | Architecture schematic and region-graph maps |
| `codehash.py` | Hash of executable code, ignoring comments and docstrings |

### Which files you need

The two model families are independent; only `fmnist_data.py` is shared.

| For | Files |
|---|---|
| Sum-product network | `fmnist_data.py`, `spn.py`, `train_spn.py`, `verify_spn.py`, `plot_spn.py`, `make_figures.py` |
| Restricted Boltzmann machine and Boltzmann machine | `fmnist_data.py`, `bm_rbm.py`, `ais.py`, `train_bm_rbm.py`, `verify_bm_rbm.py` |
| Mixture baselines | `fmnist_data.py`, `baselines.py` |

`regen_figures.py` works with either family and additionally imports `spn.py`
for the network, or `bm_rbm.py` and `train_bm_rbm.py` for the energy-based
models.

## Setup

```bash
pip install -r requirements.txt
```

Fashion-MNIST and MNIST download automatically through torchvision on first run.
A fallback loader reads local IDX / CSV files if torchvision is unavailable.

## Reproducing

```bash
# exact-likelihood baselines, at the validation-selected smoothing
python baselines.py --dataset fashion --components 800 --smoothing 0.1
python baselines.py --dataset mnist   --components 800 --smoothing 0.01

# sum-product network, both region graphs
python train_spn.py --dataset fashion --region-graph spatial
python train_spn.py --dataset fashion --region-graph random

# restricted Boltzmann machine
python train_bm_rbm.py --model rbm --dataset fashion --hidden 900 \
    --weight-decay 2e-4 --max-epochs 150 \
    --ais-betas 100000 --ais-chains 200 --ais-sweeps 15

# validation against exhaustive enumeration
python verify_spn.py
python verify_bm_rbm.py
```

The same commands with `--dataset mnist` reproduce the MNIST results.

Data is binarized at a fixed threshold of 0.5, which is required for the partition
function to be well defined. The train/validation split is drawn once from seed
400 and cached, so every model sees an identical partition. All experiments in the
paper were run on a single NVIDIA T4 GPU.

## Results

Test log-likelihood in nats, at comparable parameter count.

| Model | Fashion-MNIST | MNIST | Parameters |
|---|---|---|---|
| Mixture of Bernoullis, K=800 | −154.80 | −118.80 | 628,000 |
| SPN, random regions | −176.34 | −161.97 | 706,800 |
| SPN, spatial regions | −137.63 | −120.81 | 706,800 |
| RBM, 150 epochs | −126.19 | −72.65 | 707,284 |

## Results

The `*_summary.json` files contain the numbers reported in the paper: test
log-likelihood, completion and reconstruction error, training configuration, and
the AIS diagnostics for the Restricted Boltzmann Machine.

## Citation

```bibtex
@article{ahmad2026matched,
  title   = {Restricted Boltzmann Machines, Bernoulli Mixtures and Sum-Product
             Networks: A Matched-Capacity Comparison on Binarized Image Data},
  author  = {Ahmad, Mo Ahsan and Ahmed, Syed Ejaz},
  journal = {Stats},
  volume  = {9},
  number  = {4},
  pages   = {84},
  year    = {2026},
  doi     = {10.3390/stats9040084}
}
```

## License

MIT
