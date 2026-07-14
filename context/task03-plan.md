# Goal

A second Schäfer-Turek implementation built on XLB that prepares **training of
learned collision operators**, in two complementary modes:

1. **Offline (like task01, but with ST-benchmark data):** harvest pre/post
   collision population pairs (f_pre, f_post) from an XLB BGK simulation of the
   ST benchmark and train a neural collision operator with a population-space
   loss (RMSRE on f, as in task01).
2. **Differentiable end-to-end (the XLB feature):** compose XLB's JAX operators
   into a differentiable LBM rollout in which the neural collision operator
   replaces BGK, and obtain gradients of a trajectory loss w.r.t. the network
   parameters through the whole simulation — the machinery that makes the
   collision operator trainable *in situ*.

# Design

## Key constraint learned in task02 (skill: lbm-schaefer-turek, item 9)

XLB's stepper jits with `self` static, so parameters stored on an operator
object are baked constants — gradients would be silently zero. Therefore the
differentiable path does NOT use `IncompressibleNavierStokesStepper`; it
re-composes the SAME XLB operator objects (stream, ZouHe inlet/outlet, halfway
bounce-back) into a pure function `step(params, f)` where params are traced
arguments. Correctness gate: with BGK collision plugged in, this composed step
must reproduce the XLB stepper's output exactly (same fp64 arrays).

## New modules

```
stbench/xlb_setup.py     # refactored out of solver_xlb: case -> XLB objects
                         #   (velocity_set, grid, BCs, stepper, masks, units)
stbench/collision_nn.py  # JAX MLP collision operator:
                         #   - per-node MLP on density-normalized populations
                         #   - closed-form conservation projection (sum df = 0,
                         #     sum df c = 0) so rho/u are conserved exactly
                         #   - rmsre population loss (task01's loss, in JAX)
stbench/diff_lbm.py      # differentiable ST pipeline:
                         #   - step(params, f, collide_fn): stream -> BCs ->
                         #     collide, from XLB operators, jit/grad-able
                         #   - bgk_collide / nn_collide plug-ins
                         #   - rollout(params, f0, K) and trajectory loss vs a
                         #     BGK reference rollout (masked to interior fluid)
train_st_collision.py    # CLI:
                         #   --mode offline: harvest pairs from an XLB BGK run
                         #     of a case, train the MLP on rmsre(f) (optax adam,
                         #     early stopping), save params + loss curve
                         #   --mode e2e: load (or init) params, differentiable
                         #     K-step rollout loss, adam steps, report gradient
                         #     health and loss decrease, save params
```

Pair harvesting uses the differentiable machinery itself: from an exported
post-collision state f, f_pre(t+1) = stream+BC(f) and f_post(t+1) = BGK(f_pre)
— which both exercises and cross-checks the composed step.

## Scope

- Demo case 2D-1 (D2Q9) at small N on CPU; the code paths are the same ones a
  server run would use at scale. 3D works through the same modules but is not
  demonstrated here.
- The MLP is deliberately plain (no D4-symmetry averaging); conservation is
  enforced by projection. Task01's symmetry architecture is the documented
  upgrade path.
- "Ready to train" means: verified gradient flow + a short demonstration that
  a few optimizer steps reduce both losses — not a converged operator (that is
  a server-scale training run).

# Steps (one verified commit each)

1. This plan.
2. Add optax dependency.
3. Refactor: extract `stbench/xlb_setup.py` from solver_xlb (behavior change:
   none; solver_xlb re-verified on a short 2D-1 run).
4. `stbench/collision_nn.py` — verify: projection makes rho/u conservation
   exact for random params; rmsre matches task01's definition on a numpy
   reference.
5. `stbench/diff_lbm.py` — verify: composed step with BGK == XLB stepper output
   (max |diff| at fp64 rounding) over multiple steps; jit works.
6. Offline mode in `train_st_collision.py` — verify: harvested pairs satisfy
   conservation pre->post; training loss decreases over a short run; trained
   operator conserves rho/u exactly.
7. E2E mode — verify: jax.grad of the rollout loss is finite and nonzero;
   a few adam steps reduce the loss; gradient of loss w.r.t. params through
   K>=10 steps has stable magnitude (no explosion).
8. README + extend the lbm-schaefer-turek skill with the differentiability
   know-how.
