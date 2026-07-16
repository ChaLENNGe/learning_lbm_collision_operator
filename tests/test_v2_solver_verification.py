"""V2 — solver verification against known answers (see docs/VV_DESIGN.md).

Analytic solutions and independent-implementation equivalence, not golden
files: goldens freeze bugs in, analytic answers cannot.
"""
import dataclasses

import numpy as np
import pytest

from stbench.cases import CASES, discretize, node_coords
from stbench.solver import Solver


def poiseuille_geometry(case, N):
    """Empty channel: same walls/inlet/outlet, no cylinder."""
    geo = discretize(case, N)
    geo.solid &= False
    geo.solid[:, 0] = geo.solid[:, -1] = True
    geo.obstacle &= False
    geo.inlet[0] = ~geo.solid[0]
    geo.outlet[-1] = ~geo.solid[-1]
    return geo


def test_poiseuille_analytic_profile():
    """The complete numpy solver loop (collision, streaming, wall bounce-back,
    inlet AND outlet BCs) against the closed-form parabola. Short channel:
    steady-state convergence time scales with domain length (task02 verified
    the full-length channel converges identically, 5x slower)."""
    case = dataclasses.replace(CASES["2D-1"], name="POISEUILLE", L=0.55)
    geo = poiseuille_geometry(case, 10)
    s = Solver(case, 10, geometry=geo)
    for _ in range(16000):
        s.step()

    y = node_coords(geo.shape[1], geo.dx, "wall")[1:-1]
    rho, u = s.macroscopic()
    mid = geo.shape[0] // 2
    ux = u[mid, 1:-1, 0] * s.units.velocity
    ana = case.inflow_profile(y)
    err = np.abs(ux - ana).max() / ana.max()
    assert err < 0.01, f"profile error {err:.3%}"
    assert np.abs(u[mid, 1:-1, 1]).max() * s.units.velocity < 1e-4

    # converged flow: in/out mass flux balance
    fin = np.sum(rho[0, 1:-1] * u[0, 1:-1, 0])
    fout = np.sum(rho[-1, 1:-1] * u[-1, 1:-1, 0])
    assert abs(fin / fout - 1) < 5e-3


def test_momentum_exchange_reconstruction_live():
    """Force recomputed from post-collision populations must equal the
    in-loop momentum-exchange force: pins the data contract (f_state,
    ordering, masks) to the physics."""
    from stbench.quantities import coefficients

    case = CASES["2D-1"]
    s = Solver(case, 8)
    for _ in range(300):
        force = s.step()

    lat, geo = s.lat, s.geo
    F = np.zeros(2)
    for i in range(lat.Q):
        F += 2.0 * s.f_post[s.me_masks[i], i].sum() * lat.c[i]
    assert np.abs(F - force).max() < 1e-12
    cD, cL = coefficients(force, case, s.units)
    assert np.isfinite(cD) and np.isfinite(cL)


@pytest.mark.filterwarnings("ignore")
def test_xlb_composed_step_equals_stepper():
    """The differentiable pipeline (trainable path) must reproduce XLB's own
    stepper bit-for-bit with BGK plugged in; anything looser would launder an
    operator-ordering mistake into every trained model."""
    import jax
    import jax.numpy as jnp

    from stbench.diff_lbm import bgk_collide_fn, make_step, rollout
    from stbench.xlb_setup import setup_xlb

    sim = setup_xlb(CASES["2D-1"], 6, 0.07)
    f_init = jnp.array(sim.f_0)
    step = jax.jit(make_step(sim, bgk_collide_fn(sim)))

    f0, f1 = sim.f_0, sim.f_1
    f_mine = f_init
    max_diff = 0.0
    for k in range(1, 31):
        f0, f1 = sim.stepper(f0, f1, sim.bc_mask, sim.missing_mask,
                             sim.omega, k)
        f0, f1 = f1, f0
        f_mine = step(None, f_mine)
        max_diff = max(max_diff, float(jnp.abs(f_mine - f0).max()))
    assert max_diff < 1e-13, max_diff

    # scan-rollout consistency with the step-by-step loop
    traj = rollout(step, None, f_init, 5)
    f_loop = f_init
    for _ in range(5):
        f_loop = step(None, f_loop)
    assert float(jnp.abs(traj[-1] - f_loop).max()) < 1e-13
