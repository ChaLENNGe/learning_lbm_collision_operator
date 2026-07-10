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


### How to cite this work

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
