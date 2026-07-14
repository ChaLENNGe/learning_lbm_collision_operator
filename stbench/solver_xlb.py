"""XLB (Autodesk, JAX backend) implementation of the Schäfer-Turek generator.

Maps the same case/geometry/units as the numpy solver onto XLB operators
(setup shared with the differentiable pipeline in stbench.xlb_setup):

  inlet     ZouHeBC("velocity") with the parabolic profile
  outlet    ZouHeBC("pressure") with rho = 1
  walls     HalfwayBounceBackBC on the channel wall nodes
  cylinder  HalfwayBounceBackBC on the cylinder nodes

and writes the identical data schema via stbench.export.DataWriter.

The cylinder force is computed with the same explicit momentum-exchange sum
over fluid->cylinder cut links as the numpy solver, NOT with XLB's
MomentumTransfer operator: for wall-mounted geometry the latter also counts
missing directions that point into other solid nodes (the channel walls at
the cylinder end caps, and solid-solid neighbors), reading stale populations
there — in this 3D benchmark that overcounted the drag by ~1/N. In 2D the
cylinder is fully surrounded by fluid and both formulations agree exactly.

One backend difference vs the numpy solver, recorded in the metadata: there
is no inflow ramp (the ZouHe profile is fixed at aux-init time), so the run
starts impulsively. XLB's pull stepper streams first and collides last, so
the state after the buffer swap is post-collision — the same f_state as the
numpy solver's exported snapshots, and the same momentum-exchange
reconstruction formula applies.
"""
import numpy as np

from stbench.xlb_setup import setup_xlb


def run_xlb(case, args):
    from stbench.export import DataWriter
    from stbench.quantities import coefficients, pressure_difference

    sim = setup_xlb(case, args.resolution, args.u_lat)
    geo, units, perm = sim.geo, sim.units, sim.perm
    n_steps = int(round(args.t_end / units.dt))

    cut_link_force = sim.cut_link_force_fn()

    writer = DataWriter(case,
                        {"solver": "stbench.solver_xlb (XLB, JAX)",
                         "resolution": args.resolution,
                         "u_lat": args.u_lat,
                         "tau": sim.tau,
                         "ramp_steps": 0,
                         "n_steps": n_steps,
                         "f_state": "post_collision"},
                        geo, units, backend="xlb")

    print(f"{case.name} xlb N={args.resolution} grid={geo.shape} "
          f"tau={sim.tau:.4f} dt={units.dt:.3e}s steps={n_steps}")

    f_0, f_1 = sim.f_0, sim.f_1
    for step in range(1, n_steps + 1):
        f_0, f_1 = sim.stepper(f_0, f_1, sim.bc_mask, sim.missing_mask,
                               sim.omega, step)
        f_0, f_1 = f_1, f_0        # the pull stepper writes the new state to f_1

        if step % args.series_every == 0 or step == n_steps:
            force = np.asarray(cut_link_force(f_0))
            cD, cL = coefficients(force, case, units)
            rho_dev, u_dev = sim.macroscopic(f_0)
            rho = np.asarray(rho_dev)[0]
            dP = pressure_difference(rho, geo, units)
            writer.record_series(step, cD, cL, dP, force)
            if step % args.fields_every == 0 or step == n_steps:
                u = np.moveaxis(np.asarray(u_dev), 0, -1)
                writer.record_fields(step, rho, u)
                print(f"  step {step:7d} t={step * units.dt:7.2f}s "
                      f"cD={cD:8.4f} cL={cL:+8.5f} dP={dP:8.5f}", flush=True)
            if step % args.f_every == 0 or step == n_steps:
                f_np = np.moveaxis(np.asarray(f_0), 0, -1)[..., perm]
                writer.record_populations(step, f_np)

    npz, meta = writer.write(args.output_dir, args.name)
    print(f"summary: {writer.summarize()}")
    print(f"wrote {npz} and {meta}")
