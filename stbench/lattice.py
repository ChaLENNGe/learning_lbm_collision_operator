"""Lattice definitions for the Schäfer-Turek benchmark solver.

A lattice (velocity set) is the discrete set of Q microscopic velocities c_i
with weights w_i used by the LBM. D2Q9 is the standard 2D choice, D3Q19 the
standard 3D one. Both satisfy the moment conditions

    sum_i w_i           = 1
    sum_i w_i c_i       = 0
    sum_i w_i c_i c_i   = cs^2 I        (cs^2 = 1/3, lattice speed of sound)

which make the quadratic equilibrium recover the Navier-Stokes equations.
"""
from dataclasses import dataclass, field

import numpy as np

CS2 = 1.0 / 3.0  # lattice speed of sound squared, same for D2Q9 and D3Q19


@dataclass(frozen=True)
class Lattice:
    name: str
    c: np.ndarray    # (Q, d) int lattice velocities
    w: np.ndarray    # (Q,)  weights
    opp: np.ndarray = field(init=False)  # (Q,) index of the opposite velocity

    def __post_init__(self):
        # opposite direction table: c[opp[i]] == -c[i], needed by bounce-back
        opp = np.array([int(np.where((self.c == -ci).all(axis=1))[0][0])
                        for ci in self.c])
        object.__setattr__(self, "opp", opp)

    @property
    def Q(self):
        return self.c.shape[0]

    @property
    def d(self):
        return self.c.shape[1]

    def feq(self, rho, u):
        """Quadratic (second-order) Maxwell-Boltzmann equilibrium.

        rho: (...,) densities; u: (..., d) velocities -> feq: (..., Q).
        """
        cu = u @ self.c.T.astype(float)                    # (..., Q)
        uu = np.sum(u * u, axis=-1)[..., None]             # (..., 1)
        return self.w * rho[..., None] * (
            1.0 + cu / CS2 + 0.5 * (cu / CS2) ** 2 - 0.5 * uu / CS2
        )


def D2Q9():
    # 0: rest, 1-4: axis-aligned, 5-8: diagonals (same ordering as lbm/stencil.py)
    c = np.array([[ 0,  0],
                  [ 1,  0], [ 0,  1], [-1,  0], [ 0, -1],
                  [ 1,  1], [-1,  1], [-1, -1], [ 1, -1]], dtype=np.int64)
    w = np.array([4/9] + [1/9]*4 + [1/36]*4)
    return Lattice("D2Q9", c, w)


def D3Q19():
    # 0: rest, 1-6: axis-aligned, 7-18: face diagonals
    axis = [[ 1, 0, 0], [-1, 0, 0],
            [ 0, 1, 0], [ 0,-1, 0],
            [ 0, 0, 1], [ 0, 0,-1]]
    diag = [[ 1, 1, 0], [-1,-1, 0], [ 1,-1, 0], [-1, 1, 0],
            [ 1, 0, 1], [-1, 0,-1], [ 1, 0,-1], [-1, 0, 1],
            [ 0, 1, 1], [ 0,-1,-1], [ 0, 1,-1], [ 0,-1, 1]]
    c = np.array([[0, 0, 0]] + axis + diag, dtype=np.int64)
    w = np.array([1/3] + [1/18]*6 + [1/36]*12)
    return Lattice("D3Q19", c, w)
