# Towards learning Lattice Boltzmann collision operators

In this repository we provide a set of jupyter notebooks which allows to reproduce the results presented in [arxiv.2212.06124](https://arxiv.org/abs/2212.06124):

1.  [create_trainset.ipynb](create_trainset.ipynb) allows to generate a training dataset (see Algorithm 1 in [arxiv.2212.06124](https://arxiv.org/abs/2212.06124) ). The training set consists of pre and post collision distribution functions generated using the LBGK collisional operator.
2.  [train_network.ipynb](train_network.ipynb) makes use of the training data to train a neural network mapping 9 pre-collisional distribution functions (input) to 9 post-collisional distribution functions (output). Conservation laws and symmetries are embedded in the network architecture ( 
using the dataset generated  
3.  [lbml_simulation.ipynb](lbml_simulation.ipynb) Implements a LBM simulation of a Taylor-Green vortex flow, where the BGK operator is replaced by a Neural Network

![image](https://github.com/agabbana/learning_lbm_collision_operator/assets/90458863/7c9b7e56-819b-4bf6-adb2-1e32184d2711)

## Headless scripts

The notebooks are also available as headless CLI scripts (shared code lives in the
`lbm/` package), suitable for running on a remote server without a display. Both a
TensorFlow and a PyTorch implementation of the network are provided so the two
frameworks can be compared. The environment is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync

# 1. generate the training dataset (defaults match the notebook: 100k samples)
uv run create_trainset.py --n-samples 100000 --seed 42

# 2. train the network (TensorFlow and/or PyTorch)
uv run train_tf.py    --epochs 200 --seed 42
uv run train_torch.py --epochs 200 --seed 42

# 3. run the Taylor-Green vortex simulation with the trained network
uv run simulate.py --backend tf
uv run simulate.py --backend torch
uv run simulate.py --backend bgk    # analytic BGK reference, no network needed
```

All outputs (datasets, weights, loss histories and decay plots as PNG) are written to
`output/` by default; every script accepts `--help` for the full list of options.
Add `--plot-fields` to `simulate.py` to also save per-dump velocity-field snapshots.

## Schäfer-Turek benchmark data generator

`stbench/` contains an LBM simulator of the [Schäfer-Turek (1996) flow-around-a-cylinder
benchmark](https://doi.org/10.1007/978-3-322-89849-4_39) for generating training data,
in two implementations (pure numpy, and [XLB](https://github.com/Autodesk/XLB) on JAX)
times two dimensionalities (D2Q9, D3Q19) — four generation combinations:

```bash
uv run generate_st_data.py --backend python --case 2D-1    # Re=20  steady
uv run generate_st_data.py --backend python --case 3D-1Z   # Re=20  steady, 3D
uv run generate_st_data.py --backend xlb    --case 2D-2    # Re=100 vortex shedding
uv run generate_st_data.py --backend xlb    --case 3D-2Z   # Re=100 unsteady, 3D
```

Each run writes `output/st_<case>_<backend>.npz` + `.json` containing the benchmark
quantities as time series (drag coefficient cD, lift coefficient cL, pressure
difference dP, plus the raw force vector), field snapshots of every available
physical quantity (density/pressure, velocity, and the raw post-collision
distribution functions f), geometry masks, and full metadata (case, unit conversion
factors, lattice scales). The data is self-contained: cD/cL can be recomputed from
the f snapshots by momentum exchange, dP from the density fields, and the Strouhal
number from the cL series —

```bash
uv run reconstruct_st_quantities.py output/st_2D1_python.npz
```

verifies exactly that against the exported series.

Accuracy expectations: laptop-scale defaults (`--resolution 20`, i.e. 20 lattice
nodes per cylinder diameter, staircase bounce-back cylinder) land within a few
percent of the benchmark reference intervals (e.g. 2D-1 gives cD≈5.97 vs reference
5.57-5.59); increase `--resolution` (and expect ~N^3(2D)/N^4(3D) cost growth) on a
server for tighter agreement. Unsteady cases need `--t-end` well past the transient
(tens of seconds of physical time) for clean cD_max/cL_max/St statistics.

### Training collision operators on the benchmark (XLB, differentiable)

`train_st_collision.py` trains a JAX neural collision operator (per-node MLP on
density-normalized populations with an exact density/momentum conservation
projection, task01's RMSRE loss on f) directly on Schäfer-Turek flow:

```bash
# supervised on (f_pre, f_post) pairs harvested from an XLB BGK run of the case
uv run train_st_collision.py --mode offline --case 2D-1

# differentiable end-to-end: gradients through a full LBM rollout (XLB JAX
# operators composed into a pure step so parameters stay trainable)
uv run train_st_collision.py --mode e2e --case 2D-1 --params output/st_collision_offline_2D1.npz
```

The e2e pipeline re-composes XLB's own stream/BC/collision operators into a pure
`step(params, f)` (verified to reproduce the XLB stepper to 1e-15 with BGK) and
takes `jax.grad` of a trajectory loss against a BGK reference rollout — the
machinery for training collision operators *in situ*. The CPU defaults are a
demonstration (offline beats the identity-collision baseline; e2e shows stable,
finite gradients and decreasing loss); production training belongs on a server,
ideally with JAX on GPU.

### Verification & validation

Tiered V&V suite (design and rationale in [docs/VV_DESIGN.md](docs/VV_DESIGN.md)):

```bash
uv run pytest                                  # V1+V2: exact physics contracts +
                                               #   solver verification (~20 s, commit gate)
uv run pytest -m validation                    # V3: benchmark validation vs the 1996
                                               #   reference values (~10 min, data gate)
ST_MODEL_NPZ=path/to/model.npz \
uv run pytest -m model                         # V4: neural-operator gates: conservation,
                                               #   beats-identity, Taylor-Green stability
```

```
@article{toward-learning-lattice-boltzmann-collision-operators,
  title={Towards learning Lattice Boltzmann collision operators},
  author={Corbetta, Alessandro and Gabbana, Alessandro and Gyrya, Vitaliy and Livescu, Daniel and Prins, Joost and Toschi, Federico},
  journal={The European Physical Journal E},
  volume={46},
  number={3},
  pages={10},
  year={2023},
  publisher={Springer},
  doi = {10.1140/epje/s10189-023-00267-w},
}
```
