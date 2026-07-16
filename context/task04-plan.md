# Goal

Design and implement best-practice verification & validation (V&V) for
(a) the two Schäfer-Turek LBM implementations (baseline numpy and pure XLB)
and (b) the neural collision-operator architectures, turning the ad-hoc
checks accumulated in tasks 02-03 and the evaluation findings into a
repeatable, tiered, gated test suite.

# Design (full rationale in docs/VV_DESIGN.md)

Four tiers, pyramid-shaped (fast+exact at the bottom, slow+physical on top):

- **V1 — physics contracts** (seconds, exact, default `pytest`): lattice
  moments, unit round-trips, geometry, conservation projection, NN operator
  conservation, BGK inversion, loss definitions.
- **V2 — solver verification vs known answers** (~2 min, default `pytest`):
  short-channel Poiseuille vs analytic profile (baseline solver + BCs);
  XLB composed differentiable step == XLB stepper (bit-level); momentum-
  exchange reconstruction on a live tiny run.
- **V3 — benchmark validation** (tens of minutes, opt-in `-m validation`):
  2D-1 quantities within resolution-scaled bands of the 1996 reference,
  2D-2 Strouhal, cross-backend consistency, data self-containedness.
- **V4 — neural-model V&V** (opt-in `-m model`, model via ST_MODEL_NPZ):
  hard gates = exact conservation, beats-identity-baseline, Taylor-Green
  energy non-growth (OOD stability probe); report-only = error stratified
  by non-equilibrium magnitude.

# Steps (one verified commit each)

1. This plan + docs/VV_DESIGN.md (design + why).
2. pytest dev dependency + marker config in pyproject.
3. tests/ V1 physics contracts — run green.
4. tests/ V2 solver verification — run green.
5. tests/ V3 benchmark validation — run once (background) to prove.
6. tests/ V4 model V&V — run against both trained models: expect
   from-baseline model to pass TG stability and xlb-offline to FAIL it
   (the suite must reproduce the evaluation's findings).
7. README pointer.
