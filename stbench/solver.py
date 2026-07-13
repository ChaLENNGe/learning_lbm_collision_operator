"""Pure-numpy LBM solver for the Schäfer-Turek benchmark (2D and 3D).

One time step (BGK / single-relaxation-time):

  1. macroscopic moments   rho = sum_i f_i,  u = sum_i f_i c_i / rho
  2. collision             f* = f + (feq(rho, u) - f) / tau
  3. momentum exchange     F  = sum_links 2 f*_i c_i   (force on the cylinder)
  4. streaming             f_i(x + c_i, t+1) = f*_i(x, t)
  5. halfway bounce-back   populations that would stream out of a solid node
                           are replaced by the reversed population leaving the
                           fluid node: f_i(x, t+1) = f*_opp(i)(x, t)
  6. inlet/outlet          non-equilibrium extrapolation (Guo): copy the
                           neighbor's non-equilibrium part onto the target
                           equilibrium (velocity at the inlet, rho=1 at the
                           outlet)

The code is dimension-generic: arrays are shaped (*grid, Q) and the same
routines run D2Q9 and D3Q19 by swapping the lattice and the geometry masks.
"""
import numpy as np

from stbench.cases import discretize
from stbench.lattice import D2Q9, D3Q19
from stbench.units import unit_system_from_resolution


class Solver:

    def __init__(self, case, N, u_lat=0.07, ramp_time=0.5, geometry=None):
        """case: stbench.cases.Case; N: nodes per cylinder diameter;
        u_lat: lattice velocity that Um is mapped to (compressibility knob);
        ramp_time: physical seconds over which the inflow is ramped up."""
        self.case = case
        self.lat = D2Q9() if case.dim == 2 else D3Q19()
        self.geo = geometry if geometry is not None else discretize(case, N)
        self.units = unit_system_from_resolution(case.D, N, case.Um, u_lat,
                                                 case.rho)
        self.tau = self.units.tau(case.nu)
        if not 0.5 < self.tau < 2.0:
            raise ValueError(f"tau={self.tau:.4f} out of the stable/accurate "
                             "range; adjust resolution or u_lat")
        self.ramp_steps = max(int(ramp_time / self.units.dt), 1)

        # inflow velocity in lattice units, full vector on the inlet plane
        prof = self.units.to_lattice_velocity(self.geo.inflow)
        self.u_inlet = np.zeros((*prof.shape, case.dim))
        self.u_inlet[..., 0] = prof

        lat, geo = self.lat, self.geo
        grid_axes = tuple(range(case.dim))

        # bounce-back masks: fluid nodes whose pull-source x - c_i is solid
        self.bb_masks = []
        # momentum-exchange masks: fluid nodes with x + c_i inside the cylinder
        self.me_masks = []
        for i in range(lat.Q):
            shift = tuple(int(s) for s in lat.c[i])
            self.bb_masks.append(geo.fluid & np.roll(geo.solid, shift, grid_axes))
            self.me_masks.append(geo.fluid
                                 & np.roll(geo.obstacle, [-s for s in shift],
                                           grid_axes))

        # start from rest; the inflow ramp avoids a strong pressure wave
        self.f = lat.feq(np.ones(geo.shape), np.zeros((*geo.shape, case.dim)))
        self.f_post = self.f.copy()
        self.step_count = 0

    # ------------------------------------------------------------------ #

    def macroscopic(self, f=None):
        f = self.f if f is None else f
        rho = f.sum(axis=-1)
        u = (f @ self.lat.c.astype(float)) / rho[..., None]
        return rho, u

    def ramp(self, step):
        """Smooth 0 -> 1 startup factor."""
        s = min(step / self.ramp_steps, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * s))

    def step(self):
        """Advance one time step; returns the lattice-units force vector on
        the cylinder (momentum-exchange method)."""
        lat, geo, case = self.lat, self.geo, self.case
        grid_axes = tuple(range(case.dim))

        # 1-2. collision
        rho, u = self.macroscopic()
        feq = lat.feq(rho, u)
        f_post = self.f + (feq - self.f) / self.tau

        # 3. momentum exchange: each cut link transfers 2 f*_i c_i to the body
        force = np.zeros(case.dim)
        for i in range(lat.Q):
            force += 2.0 * f_post[self.me_masks[i], i].sum() * lat.c[i]

        # 4. streaming (pull), periodic wrap is later overwritten by the BCs
        f_new = np.empty_like(f_post)
        for i in range(lat.Q):
            f_new[..., i] = np.roll(f_post[..., i],
                                    tuple(int(s) for s in lat.c[i]), grid_axes)

        # 5. halfway bounce-back from walls and cylinder
        for i in range(lat.Q):
            m = self.bb_masks[i]
            f_new[m, i] = f_post[m, lat.opp[i]]

        # 6. inlet: prescribed (ramped) velocity, non-equilibrium extrapolation
        rho_nb, u_nb = self.macroscopic(f_new[1])
        fneq_nb = f_new[1] - lat.feq(rho_nb, u_nb)
        u_in = self.ramp(self.step_count) * self.u_inlet
        f_in = lat.feq(rho_nb, u_in) + fneq_nb
        f_new[0][geo.inlet[0]] = f_in[geo.inlet[0]]

        #    outlet: prescribed density 1, velocity extrapolated
        rho_nb, u_nb = self.macroscopic(f_new[-2])
        fneq_nb = f_new[-2] - lat.feq(rho_nb, u_nb)
        f_out = lat.feq(np.ones_like(rho_nb), u_nb) + fneq_nb
        f_new[-1][geo.outlet[-1]] = f_out[geo.outlet[-1]]

        self.f, self.f_post = f_new, f_post
        self.step_count += 1
        return force
