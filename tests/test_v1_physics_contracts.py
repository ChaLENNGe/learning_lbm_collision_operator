"""V1 — exact physics contracts of the shared modules (see docs/VV_DESIGN.md).

Everything here is a mathematical identity: asserted at machine precision,
because where math promises exactness a loose tolerance hides bugs.
"""
import numpy as np
import pytest

from stbench.cases import CASES, discretize
from stbench.lattice import CS2, D2Q9, D3Q19
from stbench.units import UnitSystem, unit_system_from_resolution

EXACT = 1e-13


@pytest.mark.parametrize("lat", [D2Q9(), D3Q19()], ids=lambda l: l.name)
class TestLattice:

    def test_moment_conditions(self, lat):
        assert abs(lat.w.sum() - 1) < EXACT
        assert np.abs(lat.w @ lat.c).max() < EXACT
        second = np.einsum("i,ia,ib->ab", lat.w, lat.c, lat.c)
        assert np.abs(second - CS2 * np.eye(lat.d)).max() < EXACT

    def test_opposites(self, lat):
        assert np.all(lat.c[lat.opp] == -lat.c)

    def test_feq_moments_exact(self, lat):
        rng = np.random.default_rng(0)
        rho = rng.uniform(0.9, 1.1, (5, 4))
        u = rng.uniform(-0.05, 0.05, (5, 4, lat.d))
        feq = lat.feq(rho, u)
        assert np.abs(feq.sum(-1) - rho).max() < EXACT
        mom = np.einsum("...q,qa->...a", feq, lat.c)
        assert np.abs(mom - rho[..., None] * u).max() < EXACT

    def test_feq_rest_limit(self, lat):
        feq = lat.feq(np.ones(1), np.zeros((1, lat.d)))
        assert np.abs(feq - lat.w).max() < EXACT


class TestUnits:

    def test_reynolds_invariance(self):
        us = unit_system_from_resolution(0.1, 20, 1.5, 0.1)
        nu, D, U = 1e-3, 0.1, 1.0
        re_phys = U * D / nu
        re_lat = (us.to_lattice_velocity(U) * (D / us.dx)
                  / us.to_lattice_viscosity(nu))
        assert abs(re_phys - re_lat) < 1e-9

    def test_velocity_round_trip(self):
        us = UnitSystem(dx=0.005, dt=3e-4)
        assert abs(us.to_lattice_velocity(1.5) * us.velocity - 1.5) < EXACT

    def test_tau_formula(self):
        us = unit_system_from_resolution(0.1, 20, 0.3, 0.07)
        assert abs(us.tau(1e-3) - (us.to_lattice_viscosity(1e-3) / CS2 + 0.5)) \
            < EXACT


class TestGeometry:

    def test_case_reynolds_numbers(self):
        for name, re in [("2D-1", 20), ("2D-2", 100),
                         ("3D-1Z", 20), ("3D-2Z", 100)]:
            assert abs(CASES[name].Re - re) < 1e-9

    def test_2d_discretization(self):
        g = discretize(CASES["2D-1"], 20)
        assert g.shape == (441, 84)
        area = g.obstacle.sum() * g.dx ** 2
        assert abs(area / (np.pi * 0.05 ** 2) - 1) < 0.02
        prof = g.inflow[~g.solid[0]]
        assert abs(prof.mean() / CASES["2D-1"].Ubar - 1) < 5e-3
        assert not g.solid[g.probe_front_idx]
        assert not g.solid[g.probe_back_idx]
        assert all(isinstance(v, int) for v in g.probe_front_idx)

    def test_3d_discretization(self):
        g = discretize(CASES["3D-1Z"], 10)
        assert g.shape == (251, 43, 43)
        vol = g.obstacle.sum() * g.dx ** 3
        assert abs(vol / (np.pi * 0.05 ** 2 * 0.41) - 1) < 0.06
        assert not g.solid[g.probe_front_idx]


class TestNeuralOperatorContracts:

    @pytest.mark.parametrize("lat", [D2Q9(), D3Q19()], ids=lambda l: l.name)
    def test_conservation_for_random_params(self, lat):
        import jax
        from stbench.collision_nn import init_params, nn_collide

        params = init_params(jax.random.PRNGKey(0), Q=lat.Q)
        rng = np.random.default_rng(1)
        grid = (7, 5) if lat.d == 2 else (5, 4, 3)
        f = np.abs(rng.normal(0.11, 0.02, (lat.Q, *grid)))
        out = np.asarray(nn_collide(params, f, lat.c))
        assert np.abs(out.sum(0) - f.sum(0)).max() < EXACT
        mom_in = np.tensordot(f, lat.c, axes=(0, 0))
        mom_out = np.tensordot(out, lat.c, axes=(0, 0))
        assert np.abs(mom_out - mom_in).max() < EXACT

    def test_projection_idempotent_zero_moments(self):
        import jax.numpy as jnp
        from stbench.collision_nn import conservation_projection

        lat = D2Q9()
        df = jnp.asarray(np.random.default_rng(2).normal(0, 1, (9, 11)))
        p = conservation_projection(df, lat.c)
        assert np.abs(np.asarray(p.sum(0))).max() < EXACT
        assert np.abs(np.tensordot(np.asarray(p), lat.c, axes=(0, 0))).max() \
            < EXACT
        p2 = conservation_projection(p, lat.c)
        assert np.abs(np.asarray(p2 - p)).max() < EXACT

    def test_rmsre_matches_reference_definition(self):
        import jax.numpy as jnp
        from stbench.collision_nn import rmsre

        rng = np.random.default_rng(3)
        yt = np.abs(rng.normal(0.1, 0.02, (9, 100)))
        yp = yt * (1 + 0.01 * rng.normal(size=yt.shape))
        ref = np.mean(np.sqrt(np.mean(((yt - yp) / (yt + 1e-8)) ** 2, axis=0)))
        assert abs(float(rmsre(jnp.asarray(yt), jnp.asarray(yp))) - ref) < 1e-12


class TestBGKInversion:

    def test_round_trip(self):
        lat = D2Q9()
        rng = np.random.default_rng(4)
        rho = rng.uniform(0.95, 1.05, 500)
        u = rng.uniform(-0.05, 0.05, (500, 2))
        feq = lat.feq(rho, u)
        f_pre = feq + rng.normal(0, 1e-3, feq.shape)
        for tau in (0.556, 0.836, 1.7):
            f_post = f_pre + (feq_of(f_pre, lat) - f_pre) / tau
            feq2 = feq_of(f_post, lat)
            rec = feq2 + (f_post - feq2) * (tau / (tau - 1.0))
            assert np.abs(rec - f_pre).max() < 1e-11, tau


def feq_of(f, lat):
    rho = f.sum(-1)
    u = (f @ lat.c.astype(float)) / rho[..., None]
    return lat.feq(rho, u)
