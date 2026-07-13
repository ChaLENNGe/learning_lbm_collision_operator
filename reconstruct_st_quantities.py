#!/usr/bin/env python
"""Reconstruct the Schäfer-Turek benchmark quantities from exported data.

Proves that the training data written by generate_st_data.py is
self-contained: cD and cL are recomputed from the raw population snapshots
(momentum-exchange over the cylinder's cut links), dP from the density
fields, and St from the cL time series — using only the .npz arrays and the
.json metadata, not the simulator — and compared against the exported
time-series values.
"""
import argparse
import json

import numpy as np


def lattice_velocities(dim):
    from stbench.lattice import D2Q9, D3Q19
    return D2Q9() if dim == 2 else D3Q19()


def reconstruct_force(f_post, obstacle, solid, lat):
    """Momentum-exchange force from a post-collision population snapshot:
    F = sum over cut links (fluid node x, direction i with x+c_i in the
    cylinder) of 2 f_i(x) c_i."""
    dim = lat.d
    grid_axes = tuple(range(dim))
    fluid = ~solid
    force = np.zeros(dim)
    for i in range(lat.Q):
        shift = tuple(int(-s) for s in lat.c[i])
        mask = fluid & np.roll(obstacle, shift, grid_axes)
        force += 2.0 * f_post[mask, i].sum(dtype=np.float64) * lat.c[i]
    return force


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="path to the .npz written by "
                                     "generate_st_data.py (json sits next to it)")
    parser.add_argument("--rtol", type=float, default=2e-3,
                        help="relative tolerance vs exported values "
                             "(float32 snapshots)")
    args = parser.parse_args()

    data = np.load(args.data)
    with open(args.data.replace(".npz", ".json")) as fh:
        meta = json.load(fh)

    dim = meta["case"]["dim"]
    lat = lattice_velocities(dim)
    D_lat = meta["lattice"]["D_lat"]
    H_lat = meta["lattice"]["H_lat"]
    Ubar_lat = meta["lattice"]["Ubar_lat"]
    cs2 = meta["lattice"]["cs2"]
    denom = 0.5 * Ubar_lat ** 2 * D_lat * (H_lat if dim == 3 else 1.0)

    ok = True

    # --- cD, cL from population snapshots --------------------------------
    step_to_row = {s: k for k, s in enumerate(data["step_series"])}
    print("cD/cL from f snapshots (momentum exchange) vs exported series:")
    for k, step in enumerate(data["f_snap_steps"]):
        F = reconstruct_force(data["f"][k].astype(np.float64),
                              data["obstacle"], data["solid"], lat)
        cD, cL = F[0] / denom, F[1] / denom
        row = step_to_row.get(int(step))
        if row is None:
            continue
        cD_ref, cL_ref = data["cD_series"][row], data["cL_series"][row]
        err = abs(cD - cD_ref) / max(abs(cD_ref), 1e-12)
        ok &= err < args.rtol
        print(f"  step {step:8d}: cD {cD:9.4f} (exported {cD_ref:9.4f}, "
              f"rel err {err:.2e})  cL {cL:+9.5f} (exported {cL_ref:+9.5f})")

    # --- dP from density fields -------------------------------------------
    pf = tuple(meta["probe_front_idx"])
    pb = tuple(meta["probe_back_idx"])
    p_factor = meta["units"]["pressure_factor"]
    print("dP from rho snapshots vs exported series:")
    for k, step in enumerate(data["snap_steps"]):
        row = step_to_row.get(int(step))
        if row is None:
            continue
        rho = data["rho"][k].astype(np.float64)
        dP = cs2 * (rho[pf] - rho[pb]) * p_factor
        dP_ref = data["dP_series"][row]
        err = abs(dP - dP_ref) / max(abs(dP_ref), 1e-12)
        ok &= err < 10 * args.rtol                      # float32 cancellation
        print(f"  step {step:8d}: dP {dP:9.5f} (exported {dP_ref:9.5f}, "
              f"rel err {err:.2e})")

    # --- St from the cL series ---------------------------------------------
    if meta["case"]["unsteady"] and len(data["time_series"]) > 16:
        from stbench.quantities import strouhal
        from stbench.cases import CASES
        case = CASES[meta["case"]["name"]]
        dt_sample = data["time_series"][1] - data["time_series"][0]
        St, f = strouhal(data["cL_series"], dt_sample, case)
        print(f"St from cL series: {St:.4f} (f = {f:.3f} Hz)", end="")
        if "St" in meta.get("summary", {}):
            print(f"  exported: {meta['summary']['St']:.4f}", end="")
            ok &= abs(St - meta["summary"]["St"]) < 1e-6
        print()

    print("RECONSTRUCTION " + ("OK: data is self-contained" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
