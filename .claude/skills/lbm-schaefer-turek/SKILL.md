---
name: lbm-schaefer-turek
description: Know-how for LBM simulation of the Schäfer-Turek cylinder benchmark, for working with the XLB library (JAX backend), and for differentiable LBM / neural collision-operator training through XLB. Use when extending stbench/ (new cases, backends, resolutions), generating ST training data, debugging XLB (ZouHe profiles, stepper buffer swap, warp shim, MomentumTransfer pitfalls), validating an LBM solver against benchmark reference values, reconstructing cD/cL/dP/St from exported data, or training collision operators (offline on f pairs or end-to-end through rollouts).
---

# LBM Schäfer-Turek benchmark + XLB know-how

Distilled from task02 (`context/task02-plan.md`): a numpy and an XLB implementation
of the Schäfer-Turek flow-around-a-cylinder benchmark generating self-contained
training data (2D/3D × python/xlb). Read alongside the `stbench/` sources; the
sibling skill `notebook-to-headless` covers the repo's general engineering rules
(uv, bite-size verified commits, headless CLIs, `output/`).

## Part 1 — Benchmark and LBM methodology

### The benchmark in one paragraph

Schäfer & Turek 1996 (NNFM 48): channel flow past a slightly off-center circular
cylinder, rho=1, nu=1e-3, D=0.1. 2D channel 2.2×0.41, cylinder at (0.20,0.20);
3D channel 2.5×0.41×0.41, cylinder at (0.50,0.20) spanning z. Parabolic inflow
with peak Um; Ubar = 2/3·Um (2D) or 4/9·Um (3D); Re = Ubar·D/nu. Cases: 2D-1 /
3D-1Z at Re=20 (steady), 2D-2 / 3D-2Z at Re=100 (vortex shedding). Quantities:
cD, cL (from the cylinder force), dP = p(front)-p(back) at the surface probe
points, St = f·D/Ubar from the cL oscillation. Reference intervals live in
`stbench/cases.py` (do NOT invent values — the 3D-2Z entries that could not be
sourced are deliberately omitted).

### Discretization rules that matter

- Two free choices: resolution N (nodes per diameter, sets dx = D/N) and the
  lattice velocity u_lat that Um maps to (sets dt = u_lat·dx/Um). Then
  tau = 3·nu·dt/dx² + 1/2 must stay in ~(0.51, 2); u_lat ≲ 0.1 for
  incompressibility. All of this is `stbench/units.py`.
- Halfway bounce-back walls sit half a spacing inside the solid node layer:
  y_j = (j-1/2)·dx and channel height = (ny-2)·dx. Getting this off by half a
  cell shifts every quantity.
- Coefficients and St are dimensionless — compute them entirely in lattice
  units (no conversion, no bugs). Only dP needs the pressure factor
  rho_phys·(dx/dt)²; LBM pressure is p = cs²(rho-1).
- Momentum-exchange force on a stationary staircase body: over every cut link
  (fluid node x, direction i with x+c_i solid-in-body), F = Σ 2·f_i^post-collision(x)·c_i.

### Accuracy expectations (don't chase ghosts)

Staircase bounce-back at N=20 gives cD ~+7%, dP ~+2% vs the reference intervals
(2D-1); N=10-15 gives 10-30% and slowly decaying oscillations even for steady
cases. St is far more robust: 2D-2 at N=15 already lands inside [0.295, 0.305].
Errors shrink ~1/N; benchmark-grade values need curved-boundary BCs or large N
(server runs). Two independent backends agreeing within a few % at coarse N is
the practical correctness signal.

### Verification ladder (each step gates a commit)

The ladder below is now codified as the tiered pytest suite in `tests/`
(design + rationale: `docs/VV_DESIGN.md`): `pytest` = V1+V2 commit gate,
`-m validation` = V3 benchmark validation, `-m model` (+`ST_MODEL_NPZ`) = V4
neural-operator gates. Extend the suite rather than re-running ad-hoc checks.

1. Lattice moments: Σw=1, Σw·c=0, Σw·cc = cs²I; opposite table; feq moments exact.
2. Unit round-trips + Re invariance across unit systems.
3. Geometry: staircase area/volume vs analytic (<1%), profile mean = Ubar,
   probes on fluid nodes.
4. Empty channel → analytic plane Poiseuille (<1% profile error). Expect SLOW
   convergence: ~25-30k steps for a 2.2 m channel — a "10% error" at 6k steps
   is an unconverged transient, not a bug. Converged flow has flux_in = flux_out
   and inlet overdensity matching Δp = 8·mu·Um·L/H² (Δrho = Δp/cs²).
5. Steady case vs reference intervals at N=20 (accept the staircase bias).
6. Unsteady case: shedding develops, St inside the interval.
7. Cross-backend agreement (tail-averaged, coarse N, expect ~5-10%).
8. Reconstruction: recompute cD/cL from exported f snapshots, dP from rho,
   St from the cL series, using ONLY the .npz + .json — must match the
   exported series to float32 precision. This proves the data is
   self-contained (`reconstruct_st_quantities.py`).

### Data schema decisions

- npz (float32 fields) + json (all metadata: case, dx/dt/tau, unit factors,
  lattice scales, probe indices, summary). Time series cheap — sample densely
  (`--series-every 10`); f snapshots dominate size (Q floats/node; ~270 MB per
  3D N=20 snapshot) — sample sparsely and make intervals CLI knobs.
- Export post-collision populations and say so in metadata (`f_state`); the MEM
  reconstruction formula assumes it.
- Convert numpy ints/floats before json.dump (probe indices came out int64 and
  crashed the writer AFTER a full simulation — fail-late bug class; also pass a
  numpy-aware `default=`).

## Part 2 — XLB (v0.3.1, JAX backend) gotchas

Everything below cost real debugging time; check here before fighting XLB.

1. **warp shim**: xlb 0.3.1 does `from warp.utils import ScopedTimer`, removed
   in warp-lang 1.15. Before importing xlb:
   `import warp, warp.utils; warp.utils.ScopedTimer = warp.ScopedTimer`.
2. **Buffer swap**: `IncompressibleNavierStokesStepper` (pull scheme) writes the
   new state into `f_1` and returns `(f_0, f_1)` roles unchanged. You MUST
   `f_0, f_1 = f_1, f_0` after each call. Symptom of forgetting: the simulation
   is a perfect no-op (u stays exactly 0) while everything "runs".
3. **Pull stepper order is stream → BCs → collide**: the post-swap state is
   POST-COLLISION. Good: same momentum-exchange formula as a classical
   collide-then-stream code.
4. **Velocity ordering differs** from stbench.lattice (and between libraries
   generally). Build a permutation by matching velocity vectors
   (`velocity_set.c`, shape (d, Q)) and permute any exported populations to the
   schema convention. Symptom: force reconstruction off by orders of magnitude
   with plausible-looking fields.
5. **ZouHeBC** takes `bc_type` "velocity"|"pressure" and either a scalar/vector
   `prescribed_value` or a `profile` callable. JAX path: profile is a
   NO-ARGUMENT callable returning an array broadcastable to (d, *grid) — for a
   parabolic inlet on the x=0 plane return shape (d, 1, ny[, nz]). It is read
   once at aux-init, so a time-dependent ramp is not straightforward
   (jit-static self caches it): the XLB backend starts impulsively instead.
6. **MomentumTransfer overcounts wall-mounted bodies**: at the body's BC nodes
   it sums ALL missing directions, including links into other solid nodes
   (channel walls at the cylinder end caps, solid-solid neighbors), reading
   stale populations there. Free-standing bodies (2D cylinder, sphere in a free
   stream) are fine — wall-mounted 3D cylinders were ~+4% drag at N=8, ~1/N
   scaling. Fix: sum 2·f*_i·c_i over the explicit fluid→body cut links yourself
   (see `cut_link_force` in `stbench/solver_xlb.py`).
7. **Layout**: JAX fields are (Q, nx, ny[, nz]) channel-first; `Macroscopic`
   returns rho (1, *grid), u (d, *grid). `moveaxis(..., 0, -1)` to the schema's
   channel-last layout on export.
8. **Instantiation order**: velocity_set needs precision_policy + compute
   backend, then `xlb.init(...)`, then grid_factory, BCs (indices as list of
   per-axis index lists from np.where), stepper, `stepper.prepare_fields()`.
   FP64FP64 works on CPU and is worth it for verification runs.
9. **Differentiability**: XLB's JAX operators are pure functions of their array
   arguments (self is jit-static config), so they compose into custom
   differentiable pipelines — but parameters you want gradients for must flow
   as traced ARGUMENTS, not live as attributes on a jit-static operator object
   (attributes are baked constants; gradients silently zero).

## Part 3 — differentiable LBM / training collision operators through XLB

From task03 (`context/task03-plan.md`; modules `stbench/xlb_setup.py`,
`stbench/collision_nn.py`, `stbench/diff_lbm.py`, `train_st_collision.py`).

1. **The jit-static-params trap (the core insight).** XLB's stepper jits with
   `self` static, so any parameters stored on an operator object are baked
   constants: the code runs, gradients are silently zero. To train anything
   inside the loop, re-compose the stepper's OWN operator instances
   (stepper.stream / .macroscopic / .equilibrium / the BC objects) into a pure
   `step(params, f)` where params are traced arguments. XLB's JAX operator
   implementations are pure in their array arguments, so this "just works".
2. **Verify the composition before training on it**: with BGK plugged in, the
   composed step must reproduce the XLB stepper bit-for-bit (pull order:
   stream -> STREAMING BCs -> moments -> collide -> update_bc_auxilary_data /
   COLLISION BCs). We matched to 1e-15 over 50 steps. Any silent ordering
   mistake would otherwise be laundered into the trained operator.
3. **prepare_fields() is single-shot** — BCs consume their indices during mask
   construction; a second call raises AttributeError. Copy the initial f
   (`jnp.array(f_0)`) if you need to restart from t=0.
4. **Free pair harvesting**: pre/post collision pairs come from the composed
   step itself — identity collision plug-in gives f_pre (stream+BC only), BGK
   plug-in gives f_post. Gate: pairs must conserve rho/u to ~1e-12.
5. **Neural collision operator**: per-node MLP on density-normalized f with a
   closed-form conservation projection (subtract the density/momentum moments
   of df; the Gram matrix of {1, c_a} is diagonal for D2Q9/D3Q19, so
   coefficients are 1/Q and 1/sum(c_a^2)). Conservation then holds exactly for
   ANY parameters — never rely on the loss to learn it.
6. **Baselines matter**: benchmark flows are near-equilibrium, so the identity
   collision is a strong baseline (RMSRE ~6.6e-3 on 2D-1 at N=8). A short
   demo run can show decreasing loss yet still lose to identity; batch 512 /
   60 epochs beat it (4.4e-3). Always report the identity baseline next to
   the trained loss.
7. **E2E rollout training**: `lax.scan` the step, RMSRE trajectory loss vs a
   BGK reference restricted to interior fluid nodes (exclude BC-managed
   inlet/outlet planes), `jax.value_and_grad` through the whole rollout.
   Health checks each iter: loss and global grad norm finite; grad norm
   stable across iters (no explosion through K steps). Backward memory grows
   with rollout length x grid — keep K modest on CPU, scale on GPU.
8. **Loss masking mechanics**: precompute interior-node index arrays once
   (np.where -> jnp arrays) and gather inside the jitted loss; boolean-mask
   indexing inside jit would force dynamic shapes.

## Part 4 — performance notes (CPU)

- numpy backend: ~10 ms/step at 441×84 (2D N=20); 3D N=8 ≈ 0.3 s/step. XLB JAX
  CPU is comparable at these sizes; both are memory-bandwidth toys compared to
  a GPU run — treat laptop runs as verification, server runs as production.
- Long CPU runs: print progress with flush=True (block buffering hides
  everything when redirected), run via `nohup ... &` or a background task, and
  budget cost ~N³ (2D) / ~N⁴ (3D) per physical second simulated.
