# What is under the graphene? Shortcut-aware deep learning of Raman spectra

Code for the final project of *Introduction to Deep Learning* (Georgia State University, Fall 2026) by **Eesha Razia**.

The project asks whether a neural network can tell, from a single Raman spectrum, what surrounds a CVD graphene flake:
SiO₂, a bottom hBN flake, a top hBN flake, or hBN on both sides. Models are always tested on **flakes they have never
seen** (leave-one-flake-out), and five "shortcuts" that would let a model score well without learning graphene physics
are removed explicitly (the hBN peak, wavenumber-axis offsets between files, luminescence background, near-duplicate
pixels and polymer-residue bands).

> **Data.** The Raman measurements are unpublished and confidential, so they are **not** in this repository.
> `scripts/make_synthetic_data.py` writes a small synthetic dataset in the same format, so every script can be run
> and tested. Accuracies obtained on the synthetic data have no physical meaning.

## Models compared (same folds, same inputs)

| Model | Course topic | File |
|---|---|---|
| Logistic regression on 5 fitted peak features | ML basics, loss functions | `src/experiments.py` |
| PCA (10 components) + logistic regression | Unsupervised learning | `src/experiments.py` |
| 1D convolutional neural network (4 conv blocks, ~27k parameters) | CNNs, training techniques | `src/experiments.py` |
| Multilayer perceptron (fully connected) | Neural networks | `src/more_models.py` |
| Bidirectional GRU over spectral patches | Recurrent neural networks | `src/more_models.py` |
| Small Transformer encoder over spectral patches | Transformer models | `src/more_models.py` |
| Autoencoder (trained without labels) + logistic regression | Representation learning | `src/more_models.py` |

All neural networks are trained with Adam (learning rate 1e-3, weight decay 1e-4), batch size 128, 25 epochs,
flake-balanced sampling, and random ±15 cm⁻¹ shift, ±10 % intensity scaling and Gaussian-noise augmentation;
predictions are the majority vote of three random seeds.

## Install

```bash
git clone <this repository>
cd raman-hbn-graphene-dl
python3 -m pip install -r requirements.txt
```

Runs on a CPU; no GPU is needed.

## Run

Quick test on synthetic data (a few minutes):

```bash
QUICK=--quick ./run_all.sh
```

Full run (3 seeds, 25 epochs; a few hours on a laptop CPU):

```bash
./run_all.sh
```

Single steps:

```bash
python3 scripts/make_synthetic_data.py          # writes data/X_*.npy, data/axis_*.npy, data/meta_*.csv
python3 src/fit_features.py                     # Lorentzian fits of G, 2D and the D/hBN band, QC flags, hBN pixel labels
python3 src/experiments.py E2_low               # physics, PCA and CNN models plus all ablations
python3 src/more_models.py E2_low MLP,GRU,TRF,AE  # extra deep models on the same folds
python3 src/analysis.py --perm 200              # bootstrap CIs, flake-vote accuracy, permutation tests
```

Outputs go to `results/`. Set `RAMAN_DATA` and `RAMAN_OUT` to use other folders.

### Experiment names in the code

| Code name | In the report | Task |
|---|---|---|
| `E2_low` | E1 | graphene on SiO₂ vs on bottom hBN (coarse-grid files) |
| `E3_low_withinmap` | E2 | on-hBN vs off-hBN pixels inside the same map |
| `E1_high_binary` | E3 | bottom hBN vs hBN/graphene/hBN (fine-grid files) |
| `E1_high_3class` | E3, 3 classes | bottom hBN vs top hBN vs encapsulated |

### Using your own data

`src/build_dataset.py <raw-folder>` reads tab-separated Raman exports (first row = wavenumbers, then one spectrum per
row, with two coordinate columns for maps) listed in `data/file_labels.csv` (columns `rel, state, flake, config, res, fmt`)
and resamples them to a common axis.

## Repository layout

```
src/paths.py              data and output folders
src/build_dataset.py      raw exports -> resampled arrays
src/fit_features.py       peak fits, quality control, hBN pixel labels
src/experiments.py        preprocessing, leave-one-flake-out loop, physics / PCA / CNN models, ablations
src/more_models.py        MLP, GRU, Transformer, autoencoder
src/analysis.py           confidence intervals, flake vote, permutation tests
scripts/make_synthetic_data.py   synthetic test data
run_all.sh                whole pipeline
```

## License

MIT (see `LICENSE`).
