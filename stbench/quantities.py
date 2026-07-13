"""Benchmark quantities: drag/lift coefficients, pressure difference, Strouhal.

All coefficient algebra is done in lattice units — cD, cL, St are
dimensionless, so no unit conversion is involved as long as numerator and
denominator use the same unit system. Only the pressure difference carries
units (Pa) and goes through the UnitSystem.
"""
import numpy as np

from stbench.lattice import CS2


def coefficients(force_lat, case, units):
    """Drag and lift coefficients from the lattice-units force vector.

    2D: cD = 2 F_D / (rho Ubar^2 D)      (F is a force per unit depth)
    3D: cD = 2 F_D / (rho Ubar^2 D H)
    """
    Ubar_lat = units.to_lattice_velocity(case.Ubar)
    D_lat = case.D / units.dx
    denom = 0.5 * 1.0 * Ubar_lat ** 2 * D_lat          # rho_lat = 1
    if case.dim == 3:
        denom *= case.H / units.dx
    cD = force_lat[0] / denom
    cL = force_lat[1] / denom
    return cD, cL


def pressure_difference(rho, geo, units):
    """Physical pressure difference p(front) - p(back) between the probe
    nodes. LBM pressure: p_lat = cs^2 (rho - rho_ref), rho_ref = 1."""
    dp_lat = CS2 * (rho[geo.probe_front_idx] - rho[geo.probe_back_idx])
    return units.to_physical_pressure(dp_lat)


def strouhal(cl_series, dt_sample, case, tail=0.5):
    """Strouhal number St = f D / Ubar from the dominant frequency of the
    lift-coefficient series (FFT of the last `tail` fraction, Hann window).

    cl_series: cL samples spaced dt_sample seconds apart. Returns (St, f_Hz).
    """
    cl = np.asarray(cl_series, dtype=float)
    n0 = int(len(cl) * (1.0 - tail))
    sig = cl[n0:] - cl[n0:].mean()
    if len(sig) < 16:
        return np.nan, np.nan
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    freqs = np.fft.rfftfreq(len(sig), d=dt_sample)
    k = 1 + int(np.argmax(spec[1:]))                    # skip the DC bin
    f = freqs[k]
    return f * case.D / case.Ubar, f
