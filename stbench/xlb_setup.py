"""Shared XLB setup for the Schäfer-Turek benchmark.

Builds everything both XLB consumers need — the data generator
(stbench.solver_xlb) and the differentiable training pipeline
(stbench.diff_lbm) — from a Case and the two discretization choices:
velocity set, grid, boundary conditions, stepper, prepared fields, the
velocity-ordering permutation to the stbench.lattice convention, and the
fluid->cylinder cut-link indices for the momentum-exchange force.
"""
from dataclasses import dataclass, field

import numpy as np


def _shim_warp():
    """xlb 0.3.1 imports ScopedTimer from warp.utils, removed in warp 1.15."""
    import warp
    import warp.utils
    if not hasattr(warp.utils, "ScopedTimer"):
        warp.utils.ScopedTimer = warp.ScopedTimer


def _indices(mask):
    """Boolean mask -> XLB indices format (list of per-axis index lists)."""
    where = np.where(mask)
    return [w.tolist() for w in where]


@dataclass
class XLBSetup:
    case: object
    geo: object
    units: object
    tau: float
    velocity_set: object
    grid: object
    bc_inlet: object
    bc_outlet: object
    bc_walls: object
    bc_cylinder: object
    stepper: object
    f_0: object
    f_1: object
    bc_mask: object
    missing_mask: object
    macroscopic: object
    perm: np.ndarray            # ours[i] == xlb velocity perm[i]
    link_idx: list              # per direction: fluid nodes with cylinder at +c_i
    lat: object                 # stbench.lattice Lattice

    @property
    def omega(self):
        return 1.0 / self.tau

    @property
    def boundary_conditions(self):
        return [self.bc_walls, self.bc_inlet, self.bc_outlet, self.bc_cylinder]

    def cut_link_force_fn(self):
        """Jitted momentum-exchange force on the cylinder,
        F = sum over fluid->cylinder cut links of 2 f*_i c_i,
        for a post-collision population field f of shape (Q, *grid)."""
        import jax
        import jax.numpy as jnp

        perm, link_idx, c, dim = self.perm, self.link_idx, self.lat.c, self.case.dim

        @jax.jit
        def cut_link_force(f):
            F = jnp.zeros(dim)
            for i in range(c.shape[0]):
                fi = f[(perm[i], *link_idx[i])]
                F = F + 2.0 * fi.sum() * jnp.asarray(c[i], dtype=f.dtype)
            return F

        return cut_link_force


def setup_xlb(case, resolution, u_lat):
    _shim_warp()
    import jax.numpy as jnp
    import xlb
    from xlb import velocity_set as vset
    from xlb.compute_backend import ComputeBackend
    from xlb.grid import grid_factory
    from xlb.operator.boundary_condition import HalfwayBounceBackBC, ZouHeBC
    from xlb.operator.macroscopic import Macroscopic
    from xlb.operator.stepper import IncompressibleNavierStokesStepper
    from xlb.precision_policy import PrecisionPolicy

    from stbench.cases import discretize
    from stbench.lattice import D2Q9, D3Q19
    from stbench.units import unit_system_from_resolution

    compute_backend = ComputeBackend.JAX
    precision_policy = PrecisionPolicy.FP64FP64
    vs_cls = getattr(vset, "D2Q9" if case.dim == 2 else "D3Q19")
    velocity_set = vs_cls(precision_policy=precision_policy,
                          compute_backend=compute_backend)
    xlb.init(velocity_set=velocity_set, default_backend=compute_backend,
             default_precision_policy=precision_policy)

    geo = discretize(case, resolution)
    units = unit_system_from_resolution(case.D, resolution, case.Um, u_lat,
                                        case.rho)
    tau = units.tau(case.nu)

    grid = grid_factory(tuple(geo.shape), compute_backend=compute_backend)

    # parabolic inflow in lattice units, shaped (d, 1, ny[, nz]) so XLB can
    # broadcast it over the x axis (only inlet-plane nodes ever read it)
    prof = units.to_lattice_velocity(geo.inflow)
    u_prof = np.zeros((case.dim, 1, *prof.shape))
    u_prof[0, 0] = prof
    inflow_profile = lambda: jnp.asarray(u_prof)

    walls = geo.solid & ~geo.obstacle

    bc_inlet = ZouHeBC("velocity", profile=inflow_profile,
                       indices=_indices(geo.inlet))
    bc_outlet = ZouHeBC("pressure", prescribed_value=1.0,
                        indices=_indices(geo.outlet))
    bc_walls = HalfwayBounceBackBC(indices=_indices(walls))
    bc_cylinder = HalfwayBounceBackBC(indices=_indices(geo.obstacle))

    stepper = IncompressibleNavierStokesStepper(
        grid=grid,
        boundary_conditions=[bc_walls, bc_inlet, bc_outlet, bc_cylinder],
        collision_type="BGK",
    )
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()

    macroscopic = Macroscopic(compute_backend=compute_backend,
                              precision_policy=precision_policy,
                              velocity_set=velocity_set)

    # XLB orders the discrete velocities differently than stbench.lattice;
    # anything exported is permuted to the schema's ordering
    lat = D2Q9() if case.dim == 2 else D3Q19()
    xlb_c = np.asarray(velocity_set.c)                  # (d, Q)
    perm = np.array([int(np.where((xlb_c.T == ci).all(axis=1))[0][0])
                     for ci in lat.c])

    # fluid->cylinder cut links for the momentum-exchange force
    grid_axes = tuple(range(case.dim))
    link_idx = []
    for i in range(lat.Q):
        shift = tuple(int(-s) for s in lat.c[i])
        mask = geo.fluid & np.roll(geo.obstacle, shift, grid_axes)
        link_idx.append(tuple(jnp.asarray(w) for w in np.where(mask)))

    return XLBSetup(case=case, geo=geo, units=units, tau=tau,
                    velocity_set=velocity_set, grid=grid,
                    bc_inlet=bc_inlet, bc_outlet=bc_outlet,
                    bc_walls=bc_walls, bc_cylinder=bc_cylinder,
                    stepper=stepper, f_0=f_0, f_1=f_1,
                    bc_mask=bc_mask, missing_mask=missing_mask,
                    macroscopic=macroscopic, perm=perm, link_idx=link_idx,
                    lat=lat)
