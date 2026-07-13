"""Schäfer-Turek benchmark case definitions and discrete geometry.

Reference: M. Schäfer, S. Turek, "Benchmark Computations of Laminar Flow
Around a Cylinder", Flow Simulation with High-Performance Computers II,
NNFM 48 (1996). Geometry: channel with a slightly off-center circular
cylinder, rho = 1 kg/m^3, nu = 1e-3 m^2/s, D = 0.1 m.

    2D : channel 2.2 x 0.41,        cylinder center (0.20, 0.20)
    3D : channel 2.5 x 0.41 x 0.41, cylinder center (0.50, 0.20), axis || z

Parabolic inflow: 2D  U(y)   = 4 Um y (H-y) / H^2
                  3D  U(y,z) = 16 Um y z (H-y)(H-z) / H^4
Mean inflow velocity Ubar = 2/3 Um (2D), 4/9 Um (3D); Re = Ubar D / nu.

Grid convention (halfway bounce-back): the channel walls are one layer of
solid nodes; the physical wall sits half a spacing inside, so node j has
y = (j - 1/2) dx and the channel height is (ny - 2) dx. Along x, node i=0 is
the inlet plane (x = 0) and node nx-1 the outlet plane (x = L).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    dim: int
    L: float           # channel length [m]
    H: float           # channel height (and depth in 3D) [m]
    cyl_x: float       # cylinder center x [m]
    cyl_y: float       # cylinder center y [m]
    D: float           # cylinder diameter [m]
    Um: float          # peak inflow velocity [m/s]
    unsteady: bool
    nu: float = 1e-3   # kinematic viscosity [m^2/s]
    rho: float = 1.0   # density [kg/m^3]
    # reference intervals from the 1996 paper (None where not reliably sourced)
    reference: dict = field(default_factory=dict)

    @property
    def Ubar(self):
        return (2.0 / 3.0 if self.dim == 2 else 4.0 / 9.0) * self.Um

    @property
    def Re(self):
        return self.Ubar * self.D / self.nu

    @property
    def probe_front(self):
        """Pressure probe on the upstream cylinder surface point."""
        p = (self.cyl_x - self.D / 2, self.cyl_y)
        return p if self.dim == 2 else (*p, self.H / 2)

    @property
    def probe_back(self):
        p = (self.cyl_x + self.D / 2, self.cyl_y)
        return p if self.dim == 2 else (*p, self.H / 2)

    def inflow_profile(self, y, z=None):
        """Physical inflow velocity magnitude at wall-distance coords y (, z)."""
        H, Um = self.H, self.Um
        prof = 4.0 * Um * y * (H - y) / H ** 2
        if self.dim == 3:
            prof = 4.0 * prof * z * (H - z) / H ** 2
        return np.clip(prof, 0.0, None)


CASES = {
    "2D-1": Case("2D-1", 2, 2.2, 0.41, 0.20, 0.20, 0.1, Um=0.3, unsteady=False,
                 reference={"cD": (5.5700, 5.5900),
                            "cL": (0.0104, 0.0110),
                            "dP": (0.1172, 0.1176)}),
    "2D-2": Case("2D-2", 2, 2.2, 0.41, 0.20, 0.20, 0.1, Um=1.5, unsteady=True,
                 reference={"cD_max": (3.2200, 3.2400),
                            "cL_max": (0.9900, 1.0100),
                            "St": (0.2950, 0.3050),
                            "dP": (2.4600, 2.5000)}),
    "3D-1Z": Case("3D-1Z", 3, 2.5, 0.41, 0.50, 0.20, 0.1, Um=0.45, unsteady=False,
                  reference={"cD": (6.0500, 6.2500),
                             "cL": (0.0080, 0.0100),
                             "dP": (0.1650, 0.1750)}),
    # 3D-2Z intervals below are approximate (cD_max, St); the remaining 1996
    # values were not reliably sourced and are intentionally omitted.
    "3D-2Z": Case("3D-2Z", 3, 2.5, 0.41, 0.50, 0.20, 0.1, Um=2.25, unsteady=True,
                  reference={"cD_max": (3.2000, 3.3000),
                             "St": (0.2600, 0.3000)}),
}


@dataclass
class Geometry:
    """Discrete geometry of a case at resolution N nodes per diameter."""
    case: Case
    dx: float
    shape: tuple            # (nx, ny) or (nx, ny, nz)
    solid: np.ndarray       # bool (*shape): walls + cylinder (bounce-back nodes)
    obstacle: np.ndarray    # bool (*shape): cylinder only (for force evaluation)
    inlet: np.ndarray       # bool (*shape): inlet plane fluid nodes  (i = 0)
    outlet: np.ndarray      # bool (*shape): outlet plane fluid nodes (i = nx-1)
    probe_front_idx: tuple  # node index of the front pressure probe
    probe_back_idx: tuple
    inflow: np.ndarray      # physical inflow speed on the full inlet plane slice

    @property
    def fluid(self):
        return ~self.solid


def node_coords(n, dx, axis_kind):
    """Physical coordinates of node centers along one axis.

    axis_kind 'wall': solid layers at both ends, wall at half spacing ->
    y_j = (j - 1/2) dx; 'open': inlet/outlet planes at the end nodes ->
    x_i = i dx.
    """
    idx = np.arange(n, dtype=float)
    return (idx - 0.5) * dx if axis_kind == "wall" else idx * dx


def discretize(case, N):
    """Build the lattice geometry with N nodes per cylinder diameter."""
    dx = case.D / N

    n_wall = int(round(case.H / dx)) + 2          # +2 solid wall layers
    nx = int(round(case.L / dx)) + 1
    shape = (nx, n_wall) if case.dim == 2 else (nx, n_wall, n_wall)

    x = node_coords(nx, dx, "open")
    y = node_coords(n_wall, dx, "wall")

    solid = np.zeros(shape, dtype=bool)
    if case.dim == 2:
        solid[:, 0] = solid[:, -1] = True
        X, Y = np.meshgrid(x, y, indexing="ij")
        obstacle = (X - case.cyl_x) ** 2 + (Y - case.cyl_y) ** 2 < (case.D / 2) ** 2
        inflow = case.inflow_profile(y)
    else:
        z = y
        solid[:, 0, :] = solid[:, -1, :] = True
        solid[:, :, 0] = solid[:, :, -1] = True
        X, Y = np.meshgrid(x, y, indexing="ij")
        obstacle2d = (X - case.cyl_x) ** 2 + (Y - case.cyl_y) ** 2 < (case.D / 2) ** 2
        obstacle = np.broadcast_to(obstacle2d[:, :, None], shape).copy()
        obstacle[:, :, 0] = obstacle[:, :, -1] = False   # walls own the ends
        Yp, Zp = np.meshgrid(y, z, indexing="ij")
        inflow = case.inflow_profile(Yp, Zp)

    solid |= obstacle

    inlet = np.zeros(shape, dtype=bool)
    outlet = np.zeros(shape, dtype=bool)
    inlet[0] = ~solid[0]
    outlet[-1] = ~solid[-1]

    def nearest_fluid_node(point):
        """Nearest non-solid node to a physical point (probes sit on the
        cylinder surface, whose nearest node may be inside the staircase)."""
        target = np.array(point)
        coords = [x, y] + ([y] if case.dim == 3 else [])
        idx = tuple(int(np.argmin(np.abs(c - t))) for c, t in zip(coords, target))
        if not solid[idx]:
            return idx
        # search outward in a small neighborhood for the closest fluid node
        rng = 3
        best, best_d2 = None, np.inf
        grids = np.meshgrid(*[np.arange(max(0, i - rng), min(s, i + rng + 1))
                              for i, s in zip(idx, shape)], indexing="ij")
        for flat in zip(*[g.ravel() for g in grids]):
            if solid[flat]:
                continue
            pt = np.array([coords[a][flat[a]] for a in range(case.dim)])
            d2 = np.sum((pt - target) ** 2)
            if d2 < best_d2:
                best, best_d2 = tuple(int(v) for v in flat), d2
        return best

    return Geometry(
        case=case, dx=dx, shape=shape, solid=solid, obstacle=obstacle,
        inlet=inlet, outlet=outlet,
        probe_front_idx=nearest_fluid_node(case.probe_front),
        probe_back_idx=nearest_fluid_node(case.probe_back),
        inflow=inflow,
    )
