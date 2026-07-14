"""XLB (Autodesk, JAX backend) implementation of the Schäfer-Turek generator.

Maps the same case/geometry/units as the numpy solver onto XLB operators:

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


def run_xlb(case, args):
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
    from stbench.export import DataWriter
    from stbench.quantities import coefficients, pressure_difference
    from stbench.units import unit_system_from_resolution

    compute_backend = ComputeBackend.JAX
    precision_policy = PrecisionPolicy.FP64FP64
    vs_cls = getattr(vset, "D2Q9" if case.dim == 2 else "D3Q19")
    velocity_set = vs_cls(precision_policy=precision_policy,
                          compute_backend=compute_backend)
    xlb.init(velocity_set=velocity_set, default_backend=compute_backend,
             default_precision_policy=precision_policy)

    geo = discretize(case, args.resolution)
    units = unit_system_from_resolution(case.D, args.resolution, case.Um,
                                        args.u_lat, case.rho)
    tau = units.tau(case.nu)
    omega = 1.0 / tau
    n_steps = int(round(args.t_end / units.dt))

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
    # exported populations are permuted to the schema's ordering so that the
    # reconstruction formula is backend-independent
    from stbench.lattice import D2Q9, D3Q19
    lat = D2Q9() if case.dim == 2 else D3Q19()
    ours = lat.c
    xlb_c = np.asarray(velocity_set.c)                  # (d, Q)
    perm = np.array([int(np.where((xlb_c.T == ci).all(axis=1))[0][0])
                     for ci in ours])

    # momentum exchange on the fluid->cylinder cut links, F = sum 2 f*_i c_i
    # (f in XLB is (Q, *grid); link indices precomputed per direction)
    grid_axes = tuple(range(case.dim))
    link_idx = []
    for i in range(lat.Q):
        shift = tuple(int(-s) for s in lat.c[i])
        mask = geo.fluid & np.roll(geo.obstacle, shift, grid_axes)
        link_idx.append(tuple(jnp.asarray(w) for w in np.where(mask)))

    import jax

    @jax.jit
    def cut_link_force(f):
        F = jnp.zeros(case.dim)
        for i in range(lat.Q):
            fi = f[(perm[i], *link_idx[i])]
            F = F + 2.0 * fi.sum() * jnp.asarray(ours[i], dtype=f.dtype)
        return F

    writer = DataWriter(case,
                        {"solver": "stbench.solver_xlb (XLB, JAX)",
                         "resolution": args.resolution,
                         "u_lat": args.u_lat,
                         "tau": tau,
                         "ramp_steps": 0,
                         "n_steps": n_steps,
                         "f_state": "post_collision"},
                        geo, units, backend="xlb")

    print(f"{case.name} xlb N={args.resolution} grid={geo.shape} "
          f"tau={tau:.4f} dt={units.dt:.3e}s steps={n_steps}")

    for step in range(1, n_steps + 1):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0        # the pull stepper writes the new state to f_1

        if step % args.series_every == 0 or step == n_steps:
            force = np.asarray(cut_link_force(f_0))
            cD, cL = coefficients(force, case, units)
            rho_dev, u_dev = macroscopic(f_0)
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
