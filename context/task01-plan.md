# Goal

Make this repo a headless script rather than separated ipynb notebooks so it can be
run and developed efficiently on a remote private server (no display, no jupyter).

After making a headless script, make a PyTorch version as another script so the two
frameworks can be compared easily.

# Introduction

- This repo is the implementation of the paper
  `context-private/01-Corbetta-2023-PIML-PINN-LBM-operator-10189_2023_Article_267.pdf`
  ("Towards learning Lattice Boltzmann collision operators", Corbetta et al., EPJ E 2023,
  arxiv.2212.06124).
- Current state: three notebooks + `utils.py`
  1. `create_trainset.ipynb` — generate (f_pre, f_post) pairs with the LBGK operator
     (Algorithm 1 of the paper).
  2. `train_network.ipynb` — TensorFlow/Keras network mapping 9 pre-collision to 9
     post-collision distributions; D4 symmetry group averaging + algebraic
     reconstruction enforce conservation laws and symmetries.
  3. `lbml_simulation.ipynb` — Taylor–Green vortex LBM simulation where BGK collision is
     replaced by the trained network; validates decay rate against the analytic solution.

# Engineering constraints

- Use system-wide `uv` to manage the Python virtual environment (deps in `pyproject.toml`,
  `uv sync` / `uv run`).
- Git commit for each granular logic change.
- Target machine has no GPU: CPU-only TensorFlow and PyTorch (CPU wheels).
- Headless: matplotlib `Agg` backend; all figures saved as PNG files, never `plt.show()`.
- Python 3.12 (`.python-version` already present).

# Design

## Layout

```
lbm/                     # shared package (framework-agnostic where possible)
  __init__.py
  stencil.py             # D2Q9 stencil, equilibrium (numpy+numba, from utils.py)
  dataset.py             # trainset generation logic (from create_trainset.ipynb)
  simulation.py          # Taylor-Green LBM loop, takes a collision callable;
                         # data collection + plotting helpers (save PNG)
  model_tf.py            # Keras model: D4Symmetry, D4AntiSymmetry,
                         # AlgReconstruction, rmsre loss (from train_network.ipynb)
  model_torch.py         # PyTorch port of the same architecture
create_trainset.py       # CLI: generate dataset -> .npz
train_tf.py              # CLI: train Keras model  -> weights + loss-history PNG
train_torch.py           # CLI: train PyTorch model -> weights + loss-history PNG
simulate.py              # CLI: run TG-vortex sim with --backend {tf,torch},
                         #      save decay plot + velocity-field PNGs, print mass error
output/                  # default location for datasets/models/plots (gitignored)
```

Notebooks stay in place for reference; `utils.py` content moves into `lbm/stencil.py`
(keep `utils.py` untouched so notebooks keep working).

## CLI conventions

- `argparse` with defaults matching the notebook values
  (n_samples=100_000, epochs=200, batch=32, patience=50, nx=ny=32, niter=1000, ...).
- Every script accepts `--output-dir` (default `output/`) and seeds
  (`--seed`) for reproducibility.
- float64 everywhere, as in the notebooks.

## PyTorch port fidelity

- Same architecture: shared MLP (3 hidden Dense(50, relu, no bias) + Dense(9, softmax,
  no bias), he_uniform init), applied to the 8 D4 group transforms of the input,
  AlgReconstruction of the conserved moments, inverse transforms, average.
- Same loss (RMSRE), Adam, early stopping on validation loss with best-weight restore,
  same 70/30 train/test split, same per-sample density normalization.
- Outputs saved so `simulate.py` can load either backend.

# Steps

1. **Env setup** — populate `pyproject.toml` deps (numpy, numba, matplotlib,
   scikit-learn, tensorflow-cpu, torch CPU), `uv sync`, extend `.gitignore`
   (`.venv/`, `output/`, `__pycache__/`, dataset/model files). Commit.
2. **Shared package: stencil** — `lbm/stencil.py` from `utils.py` (+ rmsre stays
   framework-specific). Commit.
3. **Dataset script** — `lbm/dataset.py` + `create_trainset.py` from
   `create_trainset.ipynb`. Verify with a small run. Commit.
4. **TF model + training script** — `lbm/model_tf.py` + `train_tf.py` from
   `train_network.ipynb`. Verify with a tiny run (few epochs on small dataset). Commit.
5. **Simulation script (TF)** — `lbm/simulation.py` + `simulate.py --backend tf` from
   `lbml_simulation.ipynb`; plots to PNG. Verify with a short run. Commit.
6. **PyTorch model + training script** — `lbm/model_torch.py` + `train_torch.py`.
   Unit-check: D4 transforms round-trip, AlgReconstruction conserves rho/ux/uy,
   symmetry equivariance of the full model. Verify tiny training run. Commit.
7. **Simulation with torch backend** — extend `simulate.py --backend torch`. Verify
   short run. Commit.
8. **End-to-end smoke test + README update** — document the new headless workflow
   (`uv run create_trainset.py ...` etc.) in README. Commit.

# Verification

- `create_trainset.py --n-samples 2000` produces an npz with non-negative f_pre/f_post
  and consistent shapes.
- Tiny training runs (both backends) reach decreasing validation loss.
- `simulate.py` (short run, e.g. niter=200) reports small relative mass error
  (architecture guarantees conservation up to float error) and produces the
  decay/analytic comparison plot.
- Full-size runs (100k samples, 200 epochs, niter=1000) are left to the user on the
  remote server; defaults reproduce the notebook settings.
