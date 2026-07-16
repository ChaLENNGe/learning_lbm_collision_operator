#!/usr/bin/env python
"""Evaluate a trained neural collision operator inside real simulations.

  --sim tg   2D Taylor-Green vortex (task01's lbm.simulation machinery with
             the collision operator swapped): decay of <|u|> compared against
             (a) the analytic solution for the operator's training tau and
             (b) a BGK run at the same tau from the same initial condition.

  --sim st   2D Schäfer-Turek benchmark in situ (stbench.diff_lbm pipeline):
             develop the flow with BGK, then continue BGK and the neural
             operator side by side from the same state and compare the
             evolution of cD and dP over a time window.

The model npz must come from train_st_collision.py; tau is read from the
sibling json (override with --tau, e.g. for models trained on mixed-tau data).
"""
import argparse
import json
import os


def load_model(path, jnp):
    import numpy as np
    loaded = np.load(path)
    params = [jnp.asarray(loaded[k]) for k in sorted(loaded.files)]
    meta = {}
    jpath = path.replace(".npz", ".json")
    if os.path.exists(jpath):
        with open(jpath) as fh:
            meta = json.load(fh)
    return params, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["tg", "st"], required=True)
    parser.add_argument("--model", required=True,
                        help="model npz from train_st_collision.py")
    parser.add_argument("--tau", type=float, default=None,
                        help="override the training tau (analytic/BGK ref)")
    # tg knobs
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--niter", type=int, default=1000)
    parser.add_argument("--dumpit", type=int, default=50)
    parser.add_argument("--u0", type=float, default=0.01)
    # st knobs
    parser.add_argument("--case", default="2D-1")
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--u-lat", type=float, default=0.07)
    parser.add_argument("--warmup-time", type=float, default=1.5)
    parser.add_argument("--window-time", type=float, default=2.0,
                        help="st: physical seconds simulated with each operator")
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--output-dir",
                        default=os.path.expanduser("~/lbm-st-training/eval"))
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    params, meta = load_model(args.model, jnp)
    tau = args.tau if args.tau is not None else meta.get("tau")
    assert tau is not None, "tau not in model json; pass --tau"
    if args.name is None:
        args.name = (f"eval_{args.sim}_" +
                     os.path.basename(args.model).replace(".npz", ""))
    os.makedirs(args.output_dir, exist_ok=True)

    if args.sim == "tg":
        run_tg(args, params, tau, jnp)
    else:
        run_st(args, params, tau, jnp)


def run_tg(args, params, tau, jnp):
    """Taylor-Green: neural vs BGK(tau) vs analytic decay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from lbm.simulation import bgk_collide, run_simulation
    from stbench.collision_nn import nn_collide
    from stbench.lattice import CS2, D2Q9

    lat = D2Q9()

    def collide_nn(fpre):                      # (N, 9) density-normalized
        out = nn_collide(params, jnp.asarray(fpre.T), lat.c)
        return np.asarray(out).T

    nx = args.nx
    results = {}
    for label, collide in (("nn", collide_nn), ("bgk", bgk_collide(tau))):
        dump, mass_err = run_simulation(collide, nx=nx, ny=nx,
                                        niter=args.niter, dumpit=args.dumpit,
                                        u0=args.u0)
        ts = np.arange(0, args.niter, args.dumpit)
        amp = np.array([np.mean(np.hypot(dump[dump[:, 0] == t, 2],
                                         dump[dump[:, 0] == t, 3]))
                        for t in ts])
        results[label] = amp
        print(f"TG {label:3s}: mass err {mass_err:.3e}, "
              f"<|u|> {amp[0]:.5f} -> {amp[-1]:.6f}")

    nu = (tau - 0.5) * CS2
    ana = results["bgk"][0] * np.exp(-2 * nu * ts / (nx / (2 * np.pi)) ** 2)

    rel_nn_ana = np.abs(results["nn"] - ana) / ana
    rel_bgk_ana = np.abs(results["bgk"] - ana) / ana
    rel_nn_bgk = np.abs(results["nn"] - results["bgk"]) / results["bgk"]
    print(f"decay rel err vs analytic: nn max {rel_nn_ana.max():.3%} "
          f"(bgk max {rel_bgk_ana.max():.3%}); nn vs bgk max "
          f"{rel_nn_bgk.max():.3%}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(ts, results["bgk"], "o-", label=f"BGK tau={tau:.3f}")
    ax.semilogy(ts, results["nn"], "s-", label="neural collision")
    ax.semilogy(ts, ana, "--", label="analytic")
    ax.set_xlabel("t [steps]"); ax.set_ylabel(r"$\langle |u| \rangle$")
    ax.legend(frameon=False)
    fig_path = os.path.join(args.output_dir, args.name + ".png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")

    _write(args, {"sim": "tg", "model": args.model, "tau": tau,
                  "nx": nx, "niter": args.niter, "u0": args.u0,
                  "t_dumps": ts.tolist(),
                  "amp_nn": results["nn"].tolist(),
                  "amp_bgk": results["bgk"].tolist(),
                  "amp_analytic": ana.tolist(),
                  "rel_err_nn_vs_analytic_max": float(rel_nn_ana.max()),
                  "rel_err_bgk_vs_analytic_max": float(rel_bgk_ana.max()),
                  "rel_err_nn_vs_bgk_max": float(rel_nn_bgk.max())})
    print(f"saved {fig_path}")


def run_st(args, params, tau, jnp):
    """ST benchmark: continue BGK and neural collision from the same
    developed state; compare cD and dP evolution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import jax

    from stbench.cases import CASES
    from stbench.diff_lbm import bgk_collide_fn, make_step, nn_collide_fn
    from stbench.quantities import coefficients, pressure_difference
    from stbench.xlb_setup import setup_xlb

    case = CASES[args.case]
    sim = setup_xlb(case, args.resolution, args.u_lat)
    if abs(sim.tau - tau) > 1e-9:
        print(f"note: sim tau {sim.tau:.4f} != model training tau {tau:.4f}")

    n_warm = int(round(args.warmup_time / sim.units.dt))
    n_win = int(round(args.window_time / sim.units.dt))
    print(f"{case.name} N={args.resolution} grid={sim.geo.shape} "
          f"tau={sim.tau:.4f}; warmup {n_warm}, window {n_win} steps",
          flush=True)

    f0, f1 = sim.f_0, sim.f_1
    for k in range(1, n_warm + 1):
        f0, f1 = sim.stepper(f0, f1, sim.bc_mask, sim.missing_mask,
                             sim.omega, k)
        f0, f1 = f1, f0
    f_start = jnp.array(f0)

    step_bgk = jax.jit(make_step(sim, bgk_collide_fn(sim)))
    step_nn = jax.jit(make_step(sim, nn_collide_fn(sim)))
    cut_link_force = sim.cut_link_force_fn()

    series = {}
    for label, step, p in (("bgk", step_bgk, None), ("nn", step_nn, params)):
        f = f_start
        rows = []
        mass0 = float(jnp.sum(f))
        for k in range(1, n_win + 1):
            f = step(p, f)
            if k % args.sample_every == 0:
                F = np.asarray(cut_link_force(f))
                cD, cL = coefficients(F, case, sim.units)
                rho = np.asarray(sim.macroscopic(f)[0])[0]
                dP = pressure_difference(rho, sim.geo, sim.units)
                rows.append((k, cD, cL, dP))
        mass_drift = abs(float(jnp.sum(f)) - mass0) / mass0
        series[label] = np.array(rows)
        print(f"ST {label:3s}: cD {rows[0][1]:.4f} -> {rows[-1][1]:.4f}, "
              f"dP {rows[0][3]:.5f} -> {rows[-1][3]:.5f}, "
              f"mass drift {mass_drift:.3e}", flush=True)

    bgk, nn = series["bgk"], series["nn"]
    rel_cd = np.abs(nn[:, 1] - bgk[:, 1]) / np.abs(bgk[:, 1])
    rel_dp = np.abs(nn[:, 3] - bgk[:, 3]) / np.abs(bgk[:, 3])
    print(f"cD deviation vs BGK: mean {rel_cd.mean():.3%} max {rel_cd.max():.3%}")
    print(f"dP deviation vs BGK: mean {rel_dp.mean():.3%} max {rel_dp.max():.3%}")

    t = bgk[:, 0] * sim.units.dt + args.warmup_time
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, col, name in ((axes[0], 1, "cD"), (axes[1], 3, "dP")):
        ax.plot(t, bgk[:, col], label="BGK")
        ax.plot(t, nn[:, col], "--", label="neural collision")
        ax.set_ylabel(name); ax.legend(frameon=False)
    axes[1].set_xlabel("t [s]")
    fig_path = os.path.join(args.output_dir, args.name + ".png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")

    _write(args, {"sim": "st", "model": args.model, "case": args.case,
                  "resolution": args.resolution, "tau": sim.tau,
                  "warmup_time": args.warmup_time,
                  "window_time": args.window_time,
                  "steps": bgk[:, 0].tolist(),
                  "cD_bgk": bgk[:, 1].tolist(), "cD_nn": nn[:, 1].tolist(),
                  "dP_bgk": bgk[:, 3].tolist(), "dP_nn": nn[:, 3].tolist(),
                  "cD_rel_dev_mean": float(rel_cd.mean()),
                  "cD_rel_dev_max": float(rel_cd.max()),
                  "dP_rel_dev_mean": float(rel_dp.mean()),
                  "dP_rel_dev_max": float(rel_dp.max())})
    print(f"saved {fig_path}")


def _write(args, payload):
    path = os.path.join(args.output_dir, args.name + ".json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
