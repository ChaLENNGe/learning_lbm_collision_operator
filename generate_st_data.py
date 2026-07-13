#!/usr/bin/env python
"""Generate Schäfer-Turek benchmark training data with an LBM simulator.

Backends: python (numpy, this repo) or xlb (Autodesk XLB, JAX).
Cases: 2D-1 (Re=20 steady), 2D-2 (Re=100 periodic), 3D-1Z, 3D-2Z.

Exports time series of cD/cL/dP (+ force vector), field snapshots (rho, u),
post-collision population snapshots (f), geometry masks and full metadata,
so that cD, cL, dP and St can be reconstructed from the data alone
(see reconstruct_st_quantities.py).
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["python", "xlb"], default="python")
    parser.add_argument("--case", choices=["2D-1", "2D-2", "3D-1Z", "3D-2Z"],
                        default="2D-1")
    parser.add_argument("--resolution", type=int, default=20,
                        help="lattice nodes per cylinder diameter D")
    parser.add_argument("--u-lat", type=float, default=0.07,
                        help="lattice velocity that Um maps to (compressibility)")
    parser.add_argument("--t-end", type=float, default=None,
                        help="physical end time [s]; default: 25 (steady), "
                             "10 (unsteady)")
    parser.add_argument("--ramp-time", type=float, default=0.5,
                        help="inflow ramp-up time [s] (python backend)")
    parser.add_argument("--series-every", type=int, default=10,
                        help="record cD/cL/dP every N steps")
    parser.add_argument("--fields-every", type=int, default=2000,
                        help="record rho/u snapshots every N steps")
    parser.add_argument("--f-every", type=int, default=10000,
                        help="record population snapshots every N steps")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--name", default=None,
                        help="output basename (default st_<case>_<backend>)")
    args = parser.parse_args()

    from stbench.cases import CASES
    case = CASES[args.case]

    if args.t_end is None:
        args.t_end = 10.0 if case.unsteady else 25.0
    if args.name is None:
        args.name = f"st_{args.case}_{args.backend}".replace("-", "")

    if args.backend == "python":
        run_python(case, args)
    else:
        from stbench.solver_xlb import run_xlb
        run_xlb(case, args)


def run_python(case, args):
    import numpy as np

    from stbench.export import DataWriter
    from stbench.quantities import coefficients, pressure_difference
    from stbench.solver import Solver

    solver = Solver(case, args.resolution, u_lat=args.u_lat,
                    ramp_time=args.ramp_time)
    n_steps = int(round(args.t_end / solver.units.dt))

    writer = DataWriter(case,
                        {"solver": "stbench.solver.Solver",
                         "resolution": args.resolution,
                         "u_lat": args.u_lat,
                         "tau": solver.tau,
                         "ramp_steps": solver.ramp_steps,
                         "n_steps": n_steps},
                        solver.geo, solver.units, backend="python")

    print(f"{case.name} python N={args.resolution} grid={solver.geo.shape} "
          f"tau={solver.tau:.4f} dt={solver.units.dt:.3e}s steps={n_steps}")

    for step in range(1, n_steps + 1):
        force = solver.step()

        if step % args.series_every == 0 or step == n_steps:
            cD, cL = coefficients(force, case, solver.units)
            rho, u = solver.macroscopic()
            dP = pressure_difference(rho, solver.geo, solver.units)
            writer.record_series(step, cD, cL, dP, force)
            if step % args.fields_every == 0 or step == n_steps:
                writer.record_fields(step, rho, u)
                print(f"  step {step:7d} t={step*solver.units.dt:7.2f}s "
                      f"cD={cD:8.4f} cL={cL:+8.5f} dP={dP:8.5f}", flush=True)
            if step % args.f_every == 0 or step == n_steps:
                writer.record_populations(step, solver.f_post)

    npz, meta = writer.write(args.output_dir, args.name)
    print(f"summary: {writer.summarize()}")
    print(f"wrote {npz} and {meta}")


if __name__ == "__main__":
    main()
