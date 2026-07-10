---
name: notebook-to-headless
description: Convert this repo's jupyter notebooks (or similar scientific-ML notebooks) into headless CLI scripts and port the model to another framework (e.g. TF to PyTorch) for comparison. Use when asked to make notebooks runnable on a remote server, reproduce/extend the task01 headless implementation, port the collision network to a new framework, or add a new backend to simulate.py. Contains the design rationale and the verified step-by-step playbook used for task01.
---

# Notebook-to-headless conversion + framework port

How task01 (notebooks → headless scripts + PyTorch port) was designed and executed,
so the same result — or an extension of it (new backend, new task) — can be
reproduced. The plan that drove it is `context/task01-plan.md`; read it alongside
this skill.

## Part 1 — Design rationale (why the architecture looks like this)

### Shared package + thin CLIs, not standalone scripts

All logic lives in an importable package (`lbm/`); top-level scripts
(`create_trainset.py`, `train_tf.py`, `train_torch.py`, `simulate.py`) are thin
argparse wrappers. Reasons:

- **Single source of physics truth.** The stencil, dataset algorithm, and simulation
  loop are used by both frameworks. Duplicating them per framework would let the two
  versions drift, which silently invalidates the TF-vs-PyTorch comparison — the whole
  point of having two versions.
- **Framework code is quarantined.** Only `lbm/model_tf.py` and `lbm/model_torch.py`
  import TF/torch. Everything else is numpy(+numba), so a third backend (JAX, ...)
  means adding one module and one `get_collide` branch, touching nothing else.
- **Mirrored module surface.** Both model modules expose the same names (`rmsre`,
  `LBrot90`, `LBmirror`, the D4 transforms, alg reconstruction, `load_model`), and
  `train_tf.py`/`train_torch.py` are line-for-line parallel. A diff of the two files
  reviews the port.

### Collision operator as an injected callable

`lbm/simulation.py:run_simulation(collide, ...)` takes a function
`(N,9) normalized f_pre -> (N,9) f_post` instead of a model object. This is the
key decoupling: the sim loop never knows which framework produced the operator, and
it gives a free **analytic BGK reference backend** (`bgk_collide`) that serves as the
physics oracle every NN backend is judged against.

### Notebooks stay untouched

`utils.py` and the three `.ipynb` stay as-is (stencil code is *copied* into
`lbm/stencil.py`, not moved). The notebooks are the reference implementation of the
paper; keeping them runnable preserves the ability to compare against the original.
Accept the small duplication — it is frozen reference code, not living code.

### CLI conventions

- argparse defaults == notebook values (100k samples, 200 epochs, batch 32,
  patience 50, nx=ny=32, niter=1000, tau=1, u0=0.01), so a bare `uv run <script>`
  reproduces the paper setup and toy-scale flags are only for smoke tests.
- Every script: `--seed`, `--output-dir` (default `output/`, gitignored).
- Heavy imports (TF/torch) happen *after* argparse so `--help` is instant and
  `simulate.py --backend torch` never imports TF.
- Headless: `matplotlib.use("Agg")` before pyplot; every figure saved as PNG,
  never `plt.show()`.
- float64 everywhere (`keras.backend.set_floatx('float64')` /
  `torch.set_default_dtype(torch.float64)`) — conservation checks below are asserted
  at ~1e-16, which float32 cannot meet.

### Framework-parity decisions (TF ↔ PyTorch)

- Keras `he_uniform` ≡ `nn.init.kaiming_uniform_(w, nonlinearity='relu')`
  (both are U(±sqrt(6/fan_in))). No biases anywhere, as in the notebook.
- Same protocol in both trainers: density-normalize inputs, 70/30
  `train_test_split`, RMSRE loss, Adam(1e-3), early stopping on val_loss with
  best-weight restore.
- **Keras 3 reality** (TF ≥ 2.16 ships Keras 3, notebooks were Keras 2): custom-layer
  model serialization is painful, so save *weights only*
  (`tf_model.weights.h5` / `torch_model.pt`) and have `load_model()` rebuild the
  architecture then load weights. Also: `keras.Input(shape=(Q,))` inside
  `Sequential`, and losses use `tf.*` ops (the old `keras.backend` math fns are gone).
- **Known upstream bug, fixed here:** the notebook's `create_model` passed
  `ll_activation` positionally into `sequential_model`'s `activation` slot, so hidden
  layers silently ran softmax instead of relu. The scripts use relu as intended
  (commit e6c53f7). Do not reintroduce it when re-porting; expect scripts to train
  better than the notebook.

## Part 2 — Step-by-step playbook

Engineering rules throughout: system-wide `uv` for the env; **one git commit per
granular logic change, committed only after its verification passes**; target has
no GPU and no display.

1. **Understand before writing.** Read the paper PDF in `context-private/`, all
   notebooks, and `utils.py`. Identify the data flow (dataset → training →
   simulation) and the invariants the architecture guarantees (here: D4 symmetry,
   mass/momentum conservation via algebraic reconstruction). Write/extend the plan
   in `context/taskNN-plan.md` (user drafts live at `taskNN-plan-draft.md`).
   Commit the plan.
2. **Environment.** Deps in `pyproject.toml`: `tensorflow-cpu`, and CPU-only torch
   via uv index pinning:
   ```toml
   [tool.uv.sources]
   torch = [{ index = "pytorch-cpu" }]
   [[tool.uv.index]]
   name = "pytorch-cpu"
   url = "https://download.pytorch.org/whl/cpu"
   explicit = true
   ```
   (plain `torch` on Linux pulls multi-GB CUDA wheels). Extend `.gitignore`
   (`.venv/`, `output/`, `__pycache__/`, weight/dataset files). `uv sync`, verify
   all imports in one `uv run python -c`. Commit.
3. **Port bottom-up in dependency order**, one commit per stage, each verified
   before committing:
   a. `lbm/stencil.py` (copy from `utils.py`, drop framework imports). Commit.
   b. `lbm/dataset.py` + `create_trainset.py`. Verify on ~2k samples: shapes,
      all populations ≥ 0, `f_pre`/`f_post` mass and momentum equal, and
      tau=1 ⇒ `f_post == f_eq` exactly. Commit.
   c. `lbm/model_tf.py` + `train_tf.py`. Tiny run (5 epochs) must show decreasing
      val loss; then check trained-model predictions conserve density and momentum
      to ~1e-16. Commit.
   d. `lbm/simulation.py` + `simulate.py` with `bgk` and `tf` backends. Short runs
      (200–300 iters): mass error ≲ 1e-14; bgk decay matches the analytic
      Taylor-Green solution to ~1%. Commit.
   e. `lbm/model_torch.py` + `train_torch.py`. **Run the parity unit checks before
      any training** (see below). Tiny training run. Commit.
   f. Wire the torch backend into `simulate.py` (design it in from the start; this
      step is then just a verification run). Commit.
   g. README: document the `uv run` workflow. Commit.
4. **End-to-end smoke test.** Moderate scale (e.g. 30 epochs on 2k samples,
   500-iter sims, both backends + bgk). Compare per-dump ⟨|u|⟩ decay against
   `F0·exp(-2ν t/(L/2π)²)`, ν=(τ−½)cs². Expected at toy scale: bgk ~1% off
   analytic, NN backends visibly worse — that is fine; full-scale runs (100k
   samples / 200 epochs / 1000 iters, i.e. the defaults) are done by the user on
   the remote server.

### Parity unit checks for a new framework port (step 3e)

Physics invariants are the test suite — no test framework needed, a single
`uv run python` heredoc suffices. All must hold at ~1e-16 (float64):

1. D4 round-trip: `d4_antisymmetry(d4_symmetry(f)) == f` element-wise.
2. Transforms are lattice symmetries: momentum of `LBrot90(f,1)` equals momentum of
   `f` rotated +90°; `LBmirror` flips the y-momentum sign.
3. Algebraic reconstruction conserves density and momentum for arbitrary `fpred`.
4. Full untrained model conserves density/momentum and is D4-equivariant:
   `model(LBrot90(f)) == LBrot90(model(f))`.
5. Cross-framework parity: new framework's `LBrot90`/`LBmirror` outputs are
   *bit-identical* to the TF ones on the same input.

If any check fails, fix before training — training noise will mask the bug later.
