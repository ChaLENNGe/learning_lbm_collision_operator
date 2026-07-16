"""V4 — neural collision-operator V&V (docs/VV_DESIGN.md).

Opt-in (`pytest -m model`), model under test via ST_MODEL_NPZ. Hard gates are
properties any usable model must have; each encodes a failure the task03
evaluation actually observed:

  1. exact conservation (architecture contract, machine precision);
  2. beats the identity-collision baseline offline (else it adds noise);
  3. Taylor-Green energy non-growth: a-posteriori stability probe on a flow
     the model was NOT trained on — offline RMSRE of 2.1e-3 did not predict
     the 2D-1-only model's 20x energy growth.

Stratified error (by non-equilibrium magnitude) is report-only: force
fidelity lives in the strongly non-equilibrium tail, but thresholds there
are still open — promote to a gate once a training recipe reliably passes.
"""
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.model

MODEL = os.environ.get("ST_MODEL_NPZ")

requires_model = pytest.mark.skipif(
    MODEL is None, reason="set ST_MODEL_NPZ to the model npz under test")


def load_model():
    import jax.numpy as jnp
    loaded = np.load(MODEL)
    params = [jnp.asarray(loaded[k]) for k in sorted(loaded.files)]
    jpath = MODEL.replace(".npz", ".json")
    meta = {}
    if os.path.exists(jpath):
        with open(jpath) as fh:
            meta = json.load(fh)
    return params, meta


@requires_model
def test_gate1_exact_conservation():
    from stbench.collision_nn import nn_collide
    from stbench.lattice import D2Q9

    params, _ = load_model()
    lat = D2Q9()
    rng = np.random.default_rng(0)
    f = np.abs(rng.normal(0.11, 0.03, (lat.Q, 500)))
    out = np.asarray(nn_collide(params, f, lat.c))
    assert np.abs(out.sum(0) - f.sum(0)).max() < 1e-13
    mom_in = np.tensordot(f, lat.c, axes=(0, 0))
    mom_out = np.tensordot(out, lat.c, axes=(0, 0))
    assert np.abs(mom_out - mom_in).max() < 1e-13


@requires_model
def test_gate2_beats_identity_baseline():
    _, meta = load_model()
    assert "test_rmsre" in meta and "identity_rmsre" in meta, \
        "model json lacks offline metrics (retrain with current trainer)"
    assert meta["test_rmsre"] < meta["identity_rmsre"], \
        (f"model RMSRE {meta['test_rmsre']:.3e} does not beat identity "
         f"baseline {meta['identity_rmsre']:.3e}")


@requires_model
def test_gate3_taylor_green_energy_non_growth():
    """Cheap OOD stability probe on the baseline numpy simulator (an
    implementation the model never touched during training)."""
    import jax.numpy as jnp

    from lbm.simulation import run_simulation
    from stbench.collision_nn import nn_collide
    from stbench.lattice import D2Q9

    params, _ = load_model()
    lat = D2Q9()

    def collide(fpre):
        return np.asarray(nn_collide(params, jnp.asarray(fpre.T), lat.c)).T

    niter, dumpit = 400, 50
    dump, mass_err = run_simulation(collide, nx=32, ny=32,
                                    niter=niter, dumpit=dumpit, u0=0.01)
    assert mass_err < 1e-10
    ts = np.arange(0, niter, dumpit)
    amp = np.array([np.mean(np.hypot(dump[dump[:, 0] == t, 2],
                                     dump[dump[:, 0] == t, 3])) for t in ts])
    assert np.isfinite(amp).all(), "simulation blew up"
    assert amp[-1] < 1.05 * amp[0], \
        f"kinetic energy grew: <|u|> {amp[0]:.5f} -> {amp[-1]:.5f}"


@requires_model
def test_report_error_stratified_by_nonequilibrium():
    """Report-only: RMSRE per |f - feq| decile on pairs derived from the
    first training-data file recorded in the model's metadata (skipped when
    unavailable). No assertion by design."""
    import jax.numpy as jnp

    from stbench.collision_nn import nn_collide
    from stbench.lattice import D2Q9

    params, meta = load_model()
    src = meta.get("pairs_source")
    if not isinstance(src, list) or not os.path.exists(src[0]):
        pytest.skip("no readable pairs_source in model metadata")
    path = src[0]
    with open(path.replace(".npz", ".json")) as fh:
        tau = json.load(fh)["tau"]
    data = np.load(path)
    lat = D2Q9()
    interior = ~data["solid"] & ~data["inlet"] & ~data["outlet"]
    f_post = data["f"][-1][interior].astype(np.float64)
    rho = f_post.sum(-1)
    u = (f_post @ lat.c.astype(float)) / rho[:, None]
    feq = lat.feq(rho, u)
    f_pre = feq + (f_post - feq) * (tau / (tau - 1.0))

    pred = np.asarray(nn_collide(params, jnp.asarray(f_pre.T), lat.c)).T
    per_node = np.sqrt(np.mean(((f_post - pred) / (f_post + 1e-8)) ** 2, -1))
    noneq = np.abs(f_pre - feq).max(-1)
    q = np.quantile(noneq, np.linspace(0, 1, 11))
    print("\nRMSRE by non-equilibrium decile (report-only):")
    for k in range(10):
        m = (noneq >= q[k]) & (noneq <= q[k + 1])
        print(f"  decile {k}: |fneq| in [{q[k]:.2e}, {q[k+1]:.2e}] "
              f"rmsre {per_node[m].mean():.3e}")
    print(f"  overall {per_node.mean():.3e}; "
          f"top-decile/overall = {per_node[noneq >= q[9]].mean() / per_node.mean():.1f}x")
