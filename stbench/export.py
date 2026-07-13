"""Training-data export for the Schäfer-Turek generator.

One run produces two files in the output directory:

  <name>.npz   arrays:
    step_series           (n,)   step index of each time-series sample
    time_series           (n,)   physical time [s]
    cD_series, cL_series  (n,)   drag/lift coefficients (dimensionless)
    dP_series             (n,)   pressure difference [Pa]
    force_series          (n, d) lattice-units force on the cylinder
    snap_steps            (m,)   step index of each field snapshot
    rho                   (m, *grid)        density (lattice units), float32
    u                     (m, *grid, d)     velocity (lattice units), float32
    f_snap_steps          (k,)   step index of each population snapshot
    f                     (k, *grid, Q)     post-collision populations, float32
    solid, obstacle, inlet, outlet          geometry masks (bool)

  <name>.json  full metadata: case definition, discretization (dx, dt, tau,
    u_lat, grid shape), probe indices, unit-conversion factors, backend,
    derived summary quantities (cD/cL/dP steady or max, St). Everything a
    consumer needs to reconstruct cD, cL, dP and St from the arrays alone.

Reconstruction recipes (implemented in reconstruct_st_quantities.py):
  force:  F = sum over cut links of 2 f_i(x_fluid) c_i  (f = post-collision)
  cD,cL:  coefficients(F)         [needs Ubar_lat, D_lat, H_lat from json]
  dP:     cs^2 (rho[front] - rho[back]) * pressure_factor
  St:     FFT peak of cL_series tail * D / Ubar
"""
import dataclasses
import json
import os

import numpy as np


class DataWriter:

    def __init__(self, case, solver_meta, geo, units, backend):
        self.case = case
        self.geo = geo
        self.units = units
        self.meta = {
            "benchmark": "Schaefer-Turek 1996 laminar flow around a cylinder",
            "case": dataclasses.asdict(case),
            "Ubar": case.Ubar,
            "Re": case.Re,
            "backend": backend,
            "units": {
                "dx": units.dx,
                "dt": units.dt,
                "rho_phys": units.rho_phys,
                "velocity_factor": units.velocity,
                "pressure_factor": units.pressure,
                "force_factor": units.force(case.dim),
            },
            "lattice": {
                "D_lat": case.D / units.dx,
                "H_lat": case.H / units.dx,
                "Ubar_lat": units.to_lattice_velocity(case.Ubar),
                "cs2": 1.0 / 3.0,
                "rho_ref": 1.0,
            },
            "grid_shape": list(geo.shape),
            "probe_front_idx": list(geo.probe_front_idx),
            "probe_back_idx": list(geo.probe_back_idx),
            **solver_meta,
        }
        self.series = {k: [] for k in
                       ("step", "time", "cD", "cL", "dP", "force")}
        self.snaps = {"step": [], "rho": [], "u": []}
        self.f_snaps = {"step": [], "f": []}

    def record_series(self, step, cD, cL, dP, force_lat):
        s = self.series
        s["step"].append(step)
        s["time"].append(self.units.to_physical_time(step))
        s["cD"].append(cD)
        s["cL"].append(cL)
        s["dP"].append(dP)
        s["force"].append(np.asarray(force_lat, dtype=float))

    def record_fields(self, step, rho, u):
        self.snaps["step"].append(step)
        self.snaps["rho"].append(rho.astype(np.float32))
        self.snaps["u"].append(u.astype(np.float32))

    def record_populations(self, step, f_post):
        self.f_snaps["step"].append(step)
        self.f_snaps["f"].append(f_post.astype(np.float32))

    def summarize(self):
        """Derived summary quantities from the recorded series."""
        from stbench.quantities import strouhal
        s = self.series
        out = {}
        if len(s["step"]) == 0:
            return out
        if self.case.unsteady:
            n0 = len(s["cD"]) // 2                       # discard transient
            out["cD_max"] = float(np.max(s["cD"][n0:]))
            out["cL_max"] = float(np.max(s["cL"][n0:]))
            out["dP_last"] = float(s["dP"][-1])
            if len(s["time"]) > 16:
                dt_sample = s["time"][1] - s["time"][0]
                St, f = strouhal(s["cL"], dt_sample, self.case)
                out["St"], out["shedding_freq_Hz"] = float(St), float(f)
        else:
            out["cD"] = float(s["cD"][-1])
            out["cL"] = float(s["cL"][-1])
            out["dP"] = float(s["dP"][-1])
        return out

    def write(self, output_dir, name):
        os.makedirs(output_dir, exist_ok=True)
        base = os.path.join(output_dir, name)

        arrays = {
            "step_series": np.asarray(self.series["step"], dtype=np.int64),
            "time_series": np.asarray(self.series["time"]),
            "cD_series": np.asarray(self.series["cD"]),
            "cL_series": np.asarray(self.series["cL"]),
            "dP_series": np.asarray(self.series["dP"]),
            "force_series": np.asarray(self.series["force"]),
            "snap_steps": np.asarray(self.snaps["step"], dtype=np.int64),
            "rho": np.asarray(self.snaps["rho"], dtype=np.float32),
            "u": np.asarray(self.snaps["u"], dtype=np.float32),
            "f_snap_steps": np.asarray(self.f_snaps["step"], dtype=np.int64),
            "f": np.asarray(self.f_snaps["f"], dtype=np.float32),
            "solid": self.geo.solid,
            "obstacle": self.geo.obstacle,
            "inlet": self.geo.inlet,
            "outlet": self.geo.outlet,
        }
        np.savez_compressed(base + ".npz", **arrays)

        meta = dict(self.meta)
        meta["summary"] = self.summarize()

        def numpy_scalar(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            raise TypeError(f"not JSON serializable: {type(o)}")

        with open(base + ".json", "w") as fh:
            json.dump(meta, fh, indent=2, default=numpy_scalar)

        return base + ".npz", base + ".json"
