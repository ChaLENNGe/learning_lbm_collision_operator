# Training-data and model layout (`~/lbm-st-training/`)

All Schäfer-Turek training artifacts live outside the repository under
`/home/tai/lbm-st-training/`. This was intended for the data disk
(`/mnt/data`), but that mount is owned by another user without write access
for `tai`; by explicit decision the system disk is used instead (the dataset
is a few GB against 160 GB free — alert threshold if it ever exceeds 20 GB).

```
/home/tai/lbm-st-training/
├── DATA_LAYOUT.md              # copy of this document
├── data/                       # generated benchmark data (generate_st_data.py)
│   ├── baseline/               # task02 "baseline" backend: pure numpy solver
│   │   ├── st_2D1_python.npz   #   2D-1  (Re=20, steady),  resolution N=48
│   │   ├── st_2D1_python.json
│   │   ├── st_2D2_python.npz   #   2D-2  (Re=100, vortex shedding), N=48
│   │   └── st_2D2_python.json
│   └── xlb/                    # task03 "pure XLB" backend (JAX)
│       ├── st_2D1_xlb.npz / .json
│       └── st_2D2_xlb.npz / .json
├── models/                     # trained collision operators (MLP weights W0..Wn)
│   ├── xlb-offline/            # pure-XLB path: pairs harvested from a live XLB
│   │                           #   BGK run and trained in the same process
│   │                           #   ("data creation + training together")
│   ├── xlb-e2e/                # differentiable end-to-end rollout training,
│   │                           #   warm-started from xlb-offline
│   └── from-baseline-data/     # trained on pairs derived from data/baseline/*.npz
│                               #   via exact BGK inversion (--pairs-npz)
├── eval/                       # evaluate_collision_model.py results:
│                               #   eval_tg_*  Taylor-Green decay vs BGK/analytic
│                               #   eval_st_*  in-situ benchmark cD/dP vs BGK
│                               #   (.json metrics + .png plots per run)
└── logs/                       # stdout of every generation/training/eval run
```

## File contents

Each `data/**/*.npz` (float32 fields, compressed) + `.json` (metadata) pair is
self-contained — `uv run reconstruct_st_quantities.py <file.npz>` re-derives
cD/cL (momentum exchange on the f snapshots), dP (density fields) and St (cL
series) from the arrays alone. Keys: cD/cL/dP/force time series, `rho`/`u`
field snapshots, `f` post-collision population snapshots, geometry masks;
the json carries the case definition, dx/dt/tau, unit factors and summary
values. See the repo README ("Schäfer-Turek benchmark data generator").

Each `models/**/*.npz` holds MLP weight matrices `W0..Wn`; the sibling `.json`
records mode, source (live harvest / pairs files), hidden sizes, pair count,
final test RMSRE and the identity-collision baseline RMSRE.

## Sizing decisions (priority order: <500 GB > finer grid > fewer time steps)

- Resolution **N=48** nodes per cylinder diameter (grid 1057×199 ≈ 210k nodes),
  2.4× the repo default. In 2D, storage is NOT the binding constraint —
  a full f snapshot is only ~7.6 MB, so even the 500 GB budget would allow
  N ≳ 300; **CPU wall-clock is what binds** (cost ~N³ per physical second;
  the four N=48 runs already take ~1-2 h on 8 cores). N=48 is the finest grid
  that keeps the full matrix of runs to a same-day turnaround; rerun with
  larger `--resolution` on stronger hardware for finer data at negligible
  storage cost.
- Temporal sampling kept sparse per the "fewer temporal steps" priority:
  snapshots every 1000 steps (`--fields-every/--f-every 1000` → ~50 (2D-1) /
  ~80 (2D-2) snapshots per run), cheap scalar series every 20 steps.
  Simulated horizons are the physical minima: 25 s (2D-1 steady convergence),
  8 s (2D-2 developed shedding).
- Expected total: **~2-3 GB** for the four data files; models and logs are MBs.
