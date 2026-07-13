"""Lattice <-> physical unit conversion.

LBM works in lattice units: node spacing = 1, time step = 1, reference density
rho_lat = 1. A simulation of a physical problem therefore needs exactly three
scale factors, chosen here as

    dx        [m]        physical size of one lattice node spacing
    dt        [s]        physical duration of one time step
    rho_phys  [kg/m^3]   physical density corresponding to rho_lat = 1

Every other conversion factor is a product of powers of these three. The two
free discretization choices are the resolution (nodes per cylinder diameter,
fixes dx) and the characteristic lattice velocity u_lat (fixes dt through
dt = u_lat * dx / u_phys). u_lat must stay well below the lattice speed of
sound cs = 1/sqrt(3) for the flow to be effectively incompressible; the
relaxation time then follows from the physical viscosity,

    nu_lat = nu_phys * dt / dx^2,      tau = nu_lat / cs^2 + 1/2 .

Dimensionless quantities (Re, cD, cL, St) are identical in both unit systems,
which is the main correctness check used below.
"""
from dataclasses import dataclass

from stbench.lattice import CS2


@dataclass(frozen=True)
class UnitSystem:
    dx: float                 # m per lattice spacing
    dt: float                 # s per time step
    rho_phys: float = 1.0     # kg/m^3 per unit lattice density

    # --- basic factors (phys = lat * factor) -------------------------------
    @property
    def velocity(self):
        return self.dx / self.dt

    @property
    def viscosity(self):
        return self.dx ** 2 / self.dt

    @property
    def pressure(self):
        # pressure ~ density * velocity^2
        return self.rho_phys * self.velocity ** 2

    @property
    def frequency(self):
        return 1.0 / self.dt

    def force(self, d):
        """Force factor in d dimensions. In 2D the LBM force is a force per
        unit depth (N/m), which is what the 2D benchmark coefficients use."""
        return self.rho_phys * self.dx ** (d + 1) / self.dt ** 2

    # --- conversions --------------------------------------------------------
    def to_lattice_velocity(self, u_phys):
        return u_phys / self.velocity

    def to_lattice_viscosity(self, nu_phys):
        return nu_phys / self.viscosity

    def to_physical_pressure(self, p_lat):
        return p_lat * self.pressure

    def to_physical_time(self, n_steps):
        return n_steps * self.dt

    def tau(self, nu_phys):
        """BGK relaxation time for a physical viscosity."""
        return self.to_lattice_viscosity(nu_phys) / CS2 + 0.5


def unit_system_from_resolution(D_phys, nodes_per_diameter, u_phys, u_lat,
                                rho_phys=1.0):
    """Build a UnitSystem from the two discretization choices.

    D_phys: cylinder diameter [m]; nodes_per_diameter: lattice nodes across D;
    u_phys: characteristic physical velocity [m/s] mapped onto u_lat.
    """
    dx = D_phys / nodes_per_diameter
    dt = u_lat * dx / u_phys
    return UnitSystem(dx=dx, dt=dt, rho_phys=rho_phys)
