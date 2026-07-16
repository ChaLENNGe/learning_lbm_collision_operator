# V&V design: ST-benchmark solvers and neural collision operators

Verification & validation for the two Schäfer-Turek LBM implementations
(baseline numpy in `stbench/solver.py`, pure XLB in `stbench/xlb_setup.py` +
`stbench/diff_lbm.py`) and for the neural collision-operator architectures
(`stbench/collision_nn.py`). Implemented as a tiered pytest suite in `tests/`.

## Definitions (why the split matters)

Following the standard CFD V&V framing (Oberkampf & Roache; ASME V&V 20):

- **Verification** — "are we solving the equations right?" Compares code
  against *mathematics*: exact identities, analytic solutions, and equivalent
  independent implementations. Failures are bugs.
- **Validation** — "are we solving the right equations?" Compares code against
  *physics*: the 1996 Schäfer-Turek reference values. Failures may be bugs,
  under-resolution, or model error — they need interpretation, so validation
  is separated from the fast pass/fail verification tiers.
- **Model V&V** — the learned collision operator adds a third axis:
  *a-priori* metrics (offline loss on held-out pairs) versus *a-posteriori*
  behavior (stability and accuracy inside a running simulation). Task03's
  evaluation proved these are NOT interchangeable: a model with test RMSRE
  2.1e-3 was unconditionally unstable on Taylor-Green and drifted 45% in cD
  in situ. A-posteriori gates are therefore mandatory, not optional.

## The tier pyramid and its rationale

Fast, exact, always-on checks at the bottom; slow, physical, interpreted
checks at the top. Each tier gates a different activity.

### V1 — physics contracts (seconds; runs on bare `pytest`; commit gate)

Exact mathematical identities of the shared physics modules:
lattice moment conditions (Σw=1, Σwc=0, Σwcc=cs²I), opposite-velocity table,
feq moments; unit round-trips and Reynolds invariance; discrete geometry
(staircase volume vs πr², inflow mean = Ubar, probes on fluid nodes);
conservation projection (zero moments, idempotence); neural operator
conservation for *random* parameters; BGK inversion round-trip; RMSRE
definition against an independent numpy formula.

*Why:* every one of these maps to a real failure mode encountered while
building the code (velocity-ordering permutation, half-cell wall offsets,
numpy-int JSON crash, silently zero gradients, ...). They are **asserted at
1e-14, not "small"** — where mathematics promises exactness, a loose
tolerance is a hidden bug. Because they cost seconds, they run by default on
every `pytest` and are the per-commit gate.

### V2 — solver verification vs known answers (~2 min; default; commit gate)

- **Short-channel Poiseuille** (baseline solver): an empty channel must
  converge to the analytic parabola. This is the only test that exercises the
  complete numpy solver loop — collision, streaming, wall bounce-back, inlet
  AND outlet BCs — against a closed-form answer. A shortened channel
  (L=0.55 m) is used because steady convergence time scales with domain
  length; the full-length version converges identically but 5x slower
  (verified once in task02).
- **XLB composed step ≡ XLB stepper** (pure-XLB path): the differentiable
  pipeline re-implements the stepper's operator ordering; bit-level equality
  (≤1e-13) with BGK over many steps transfers all the stepper's correctness
  to the trainable path. Anything looser would let an ordering mistake be
  laundered into every trained model.
- **Momentum-exchange reconstruction** on a live tiny run: force recomputed
  from exported post-collision populations must match the in-loop force —
  this pins the data schema (f_state, ordering, masks) to the physics.

*Why analytic + equivalence rather than "regression goldens":* golden files
freeze bugs in; analytic solutions and independent-implementation equality
cannot.

### V3 — benchmark validation (tens of minutes; opt-in `pytest -m validation`;
data-release gate)

- 2D-1 (Re=20) at N=20: cD within 10% and dP within 6% of the reference
  intervals, cL positive and O(1e-2). **Tolerance bands scale with
  resolution** because the staircase-cylinder bias is ~1/N (measured: +7% cD
  at N=20, +2.5% at N=48); demanding reference-interval accuracy at coarse N
  would fail correct code, and chasing it wastes effort ("don't chase
  ghosts").
- 2D-2 (Re=100): Strouhal in [0.28, 0.32]. St is the primary coarse-grid
  validation signal — it landed inside the *published* interval already at
  N=15 while force maxima were 15-30% off, because it depends on the shedding
  dynamics, not on boundary-layer force resolution.
- **Cross-backend consistency**: tail-averaged cD/dP of the two independent
  implementations within 10% at coarse N. With no analytic solution for the
  cylinder flow, agreement of two codebases that share only the geometry
  definition is the strongest available correctness evidence.
- **Data self-containedness**: a generated dataset must allow reconstruction
  of cD/cL/dP/St from its arrays + metadata alone (the training-data
  product's contract).

*Why opt-in:* these need tens of minutes and their failures require physical
interpretation; they gate data releases and refactors of solver numerics,
not every commit.

### V4 — neural-model V&V (opt-in `pytest -m model`; model-release gate;
model under test via `ST_MODEL_NPZ`)

Hard gates — each one is a lesson the task03 evaluation taught:

1. **Exact conservation** of density/momentum on random states (machine
   precision). This is an architecture contract (the projection), so it is
   tested as exact; a model that only *approximately* conserves will
   accumulate mass error over thousands of steps.
2. **Beats the identity baseline** on held-out pairs (read from the model's
   own metadata). Near-equilibrium flows make identity a strong predictor;
   a model that loses to it adds noise, not physics.
3. **Taylor-Green energy non-growth**: a 30-second simulation probe on a flow
   the model was NOT trained on. Offline loss did not predict the 2D-1-only
   model's instability (energy grew 20x); this cheap a-posteriori gate
   catches it. Energy *non-growth* (not accuracy) is the gate because
   coarse/short TG runs have benign decay-rate error, and stability is the
   binary property that decides usability.

Report-only diagnostics (printed, not asserted, because current baselines
fail them and the right thresholds are still open research):

4. **Error stratified by non-equilibrium magnitude** on training-format
   pairs: overall RMSRE hides that force fidelity depends on the rare,
   strongly non-equilibrium boundary-layer nodes (the in-situ cD jump traced
   back to exactly this). The stratified report makes the tail visible so
   training-data weighting can be judged.

*Why hard gates + report split:* gates must be things a correct, usable model
always satisfies; diagnostics inform the next training iteration. Promoting a
diagnostic to a gate happens when a training recipe reliably passes it.

## Coverage of both implementations

Shared physics (lattice, units, geometry, quantities, export/inversion) is
tested once in V1 — both backends consume the same modules, so there is
nothing backend-specific to duplicate. The backend-specific numerics each get
their own verification anchor in V2 (analytic Poiseuille for the numpy loop;
stepper equivalence for the XLB composition), and V3's cross-backend
consistency ties the two ends together. The neural stack (V4) sits on top of
the XLB path but its contracts (conservation, baselines, TG probe) are
backend-independent by construction — the TG probe deliberately runs on the
*baseline* numpy simulator, so a model trained through XLB is validated on an
implementation it never touched during training.

## Running

```bash
uv run pytest                       # V1 + V2 (commit gate, ~2 min)
uv run pytest -m validation         # V3 (data-release gate, ~20-30 min)
ST_MODEL_NPZ=path/to/model.npz \
uv run pytest -m model              # V4 (model-release gate, ~1-2 min)
```
