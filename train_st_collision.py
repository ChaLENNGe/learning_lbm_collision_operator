#!/usr/bin/env python
"""Train a neural collision operator on the Schäfer-Turek benchmark via XLB.

Two modes:

  --mode offline   Harvest (f_pre, f_post) collision pairs from an XLB BGK
                   simulation of the case and train the JAX MLP collision
                   operator (stbench.collision_nn) supervised, with the
                   task01 population loss (RMSRE on f).

  --mode e2e       Differentiable end-to-end: roll the LBM simulation out
                   with the neural operator in place of BGK — composed from
                   XLB's own JAX operators (stbench.diff_lbm) — and take
                   jax.grad of the trajectory-vs-BGK loss through the whole
                   rollout. Demonstrates working gradient flow and runs a few
                   optimizer steps; converged training is a server-scale run.

Both modes write <name>.npz (MLP weights W0..Wn) + <name>.json (metadata)
into --output-dir; --params warm-starts either mode from a previous run.
"""
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offline", "e2e"], default="offline")
    parser.add_argument("--case", default="2D-1",
                        choices=["2D-1", "2D-2", "3D-1Z", "3D-2Z"])
    parser.add_argument("--resolution", type=int, default=8)
    parser.add_argument("--u-lat", type=float, default=0.07)
    parser.add_argument("--warmup-time", type=float, default=1.0,
                        help="physical seconds of BGK flow development before "
                             "harvesting/training")
    parser.add_argument("--hidden", type=int, nargs="+", default=[50, 50, 50])
    parser.add_argument("--params", default=None,
                        help="npz of MLP weights to warm-start from")
    parser.add_argument("--seed", type=int, default=0)
    # offline knobs
    parser.add_argument("--n-states", type=int, default=20,
                        help="offline: flow states to harvest pairs from")
    parser.add_argument("--state-every", type=int, default=25,
                        help="offline: steps between harvested states")
    parser.add_argument("--pairs-npz", nargs="+", default=None,
                        help="offline: train on (f_pre, f_post) pairs derived "
                             "from generate_st_data.py exports instead of "
                             "harvesting from a fresh XLB run; f_pre is "
                             "recovered by exact BGK inversion (needs tau != 1)")
    parser.add_argument("--max-pairs", type=int, default=500_000,
                        help="offline: random subsample cap on training pairs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    # e2e knobs
    parser.add_argument("--rollout-steps", type=int, default=10)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    if args.name is None:
        args.name = f"st_collision_{args.mode}_{args.case}".replace("-", "")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    from stbench.cases import CASES
    from stbench.collision_nn import init_params, rmsre
    from stbench.diff_lbm import (bgk_collide_fn, interior_indices, make_step,
                                  make_trajectory_loss, nn_collide_fn, rollout)

    if args.mode == "offline" and args.pairs_npz:
        # data-only path: no XLB, no simulation — train from exported files
        run_offline_from_npz(args, jax, jnp, np)
        return

    from stbench.xlb_setup import setup_xlb

    case = CASES[args.case]
    sim = setup_xlb(case, args.resolution, args.u_lat)
    Q = sim.lat.Q

    if args.params:
        loaded = np.load(args.params)
        params = [jnp.asarray(loaded[k]) for k in sorted(loaded.files)]
        print(f"warm-started params from {args.params}")
    else:
        params = init_params(jax.random.PRNGKey(args.seed), Q=Q,
                             hidden=tuple(args.hidden))

    # --- develop the flow with XLB's BGK stepper --------------------------
    n_warm = int(round(args.warmup_time / sim.units.dt))
    print(f"{case.name} N={args.resolution} grid={sim.geo.shape} "
          f"tau={sim.tau:.4f}; warmup {n_warm} steps", flush=True)
    f0, f1 = sim.f_0, sim.f_1
    for k in range(1, n_warm + 1):
        f0, f1 = sim.stepper(f0, f1, sim.bc_mask, sim.missing_mask,
                             sim.omega, k)
        f0, f1 = f1, f0

    step_bgk = jax.jit(make_step(sim, bgk_collide_fn(sim)))
    idx = interior_indices(sim.geo)

    if args.mode == "offline":
        run_offline(args, sim, params, f0, step_bgk, idx,
                    jax, jnp, np, rmsre)
    else:
        run_e2e(args, sim, params, f0, step_bgk, idx, jax, jnp, np,
                make_step, nn_collide_fn, make_trajectory_loss, rollout)


def save_params(args, params, meta, np):
    os.makedirs(args.output_dir, exist_ok=True)
    base = os.path.join(args.output_dir, args.name)
    np.savez(base + ".npz",
             **{f"W{i}": np.asarray(w) for i, w in enumerate(params)})
    with open(base + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {base}.npz and {base}.json")


def subsample_pairs(args, f_pre, f_post, np):
    if len(f_pre) > args.max_pairs:
        keep = np.random.default_rng(args.seed).choice(
            len(f_pre), args.max_pairs, replace=False)
        f_pre, f_post = f_pre[keep], f_post[keep]
        print(f"subsampled to {args.max_pairs} pairs (--max-pairs)")
    return f_pre, f_post


def run_offline(args, sim, params, f0, step_bgk, idx, jax, jnp, np, rmsre):
    """Supervised training on pairs harvested from a live XLB BGK run."""
    from stbench.diff_lbm import make_step

    # f_pre = post-streaming state: the composed step with identity collision
    step_id = jax.jit(make_step(sim, lambda p, f, feq, rho, u: f))

    f_pre_lst, f_post_lst = [], []
    f = f0
    for s in range(args.n_states):
        f_pre = step_id(None, f)          # stream+BC only -> pre-collision
        f_post = step_bgk(None, f)        # full BGK step  -> post-collision
        f_pre_lst.append(np.asarray(f_pre[(slice(None), *idx)]).T)
        f_post_lst.append(np.asarray(f_post[(slice(None), *idx)]).T)
        for _ in range(args.state_every):  # advance the flow between states
            f = step_bgk(None, f)

    f_pre = np.concatenate(f_pre_lst)                 # (M, Q)
    f_post = np.concatenate(f_post_lst)
    # pairs conserve rho/u by construction of BGK -- sanity gate
    c = np.asarray(sim.velocity_set.c).T
    assert np.abs(f_pre.sum(1) - f_post.sum(1)).max() < 1e-12
    assert np.abs(f_pre @ c - f_post @ c).max() < 1e-12

    f_pre, f_post = subsample_pairs(args, f_pre, f_post, np)
    train_on_pairs(args, params, f_pre, f_post, c,
                   {"pairs_source": "live-xlb-harvest", "tau": sim.tau},
                   jax, jnp, np)


def run_offline_from_npz(args, jax, jnp, np):
    """Supervised training on pairs derived from generate_st_data.py exports
    (either backend): the stored population snapshots are post-collision, and
    BGK is affine, so the pre-collision partner is recovered exactly:

        f_post = f_pre + (feq - f_pre)/tau,  feq(f_pre) == feq(f_post)
        =>  f_pre = feq + (f_post - feq) * tau/(tau - 1)      (tau != 1)

    Gate: re-applying forward BGK to the recovered f_pre must reproduce the
    stored snapshot to float32 storage precision.
    """
    import json as jsonlib

    from stbench.collision_nn import init_params
    from stbench.lattice import D2Q9, D3Q19

    f_pre_lst, f_post_lst = [], []
    lat = None
    for path in args.pairs_npz:
        data = np.load(path)
        with open(path.replace(".npz", ".json")) as fh:
            meta = jsonlib.load(fh)
        tau = meta["tau"]
        assert abs(tau - 1.0) > 1e-3, \
            f"{path}: tau=1 collapses f_post onto feq; f_pre is not recoverable"
        assert meta.get("f_state", "post_collision") == "post_collision", path
        lat = D2Q9() if meta["case"]["dim"] == 2 else D3Q19()
        interior = ~data["solid"] & ~data["inlet"] & ~data["outlet"]

        for k in range(data["f"].shape[0]):
            f_post = data["f"][k][interior].astype(np.float64)   # (M, Q)
            rho = f_post.sum(-1)
            u = (f_post @ lat.c.astype(float)) / rho[:, None]
            feq = lat.feq(rho, u)
            f_pre = feq + (f_post - feq) * (tau / (tau - 1.0))
            err = np.abs(f_pre + (feq - f_pre) / tau - f_post).max()
            assert err < 1e-5, f"{path} snapshot {k}: inversion gate {err:.1e}"
            f_pre_lst.append(f_pre)
            f_post_lst.append(f_post)
        print(f"{path}: {data['f'].shape[0]} snapshots, tau={tau:.4f}, "
              f"{interior.sum()} interior nodes each", flush=True)

    f_pre = np.concatenate(f_pre_lst)
    f_post = np.concatenate(f_post_lst)
    print(f"derived {len(f_pre)} pairs from {len(args.pairs_npz)} file(s); "
          f"BGK-inversion gate passed")

    f_pre, f_post = subsample_pairs(args, f_pre, f_post, np)
    params = init_params(jax.random.PRNGKey(args.seed), Q=lat.Q,
                         hidden=tuple(args.hidden))
    if args.params:
        loaded = np.load(args.params)
        params = [jnp.asarray(loaded[k]) for k in sorted(loaded.files)]
    train_on_pairs(args, params, f_pre, f_post, lat.c.astype(float),
                   {"pairs_source": args.pairs_npz}, jax, jnp, np)


def train_on_pairs(args, params, f_pre, f_post, c, extra_meta, jax, jnp, np):
    """Shared supervised loop: RMSRE(f) loss, adam, identity baseline."""
    import optax

    from stbench.collision_nn import nn_collide, rmsre

    f_pre, f_post = jnp.asarray(f_pre), jnp.asarray(f_post)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(f_pre))
    n_test = int(len(order) * args.test_size)
    test, train = order[:n_test], order[n_test:]
    print(f"training on {len(train)} pairs, testing on {n_test}")

    c_j = jnp.asarray(c)

    def loss_fn(params, fp, ft):
        pred = nn_collide(params, fp.T, c_j).T
        return rmsre(ft, pred, axis=-1)

    identity_loss = float(rmsre(f_post[test], f_pre[test], axis=-1))
    print(f"baseline (identity collision) test RMSRE: {identity_loss:.6e}")

    opt = optax.adam(args.lr)
    opt_state = opt.init(params)

    @jax.jit
    def step_update(p, s, fp, ft):
        val, g = jax.value_and_grad(loss_fn)(p, fp, ft)
        upd, s = opt.update(g, s)
        return optax.apply_updates(p, upd), s, val

    eval_loss = jax.jit(loss_fn)
    best = np.inf
    for epoch in range(args.epochs):
        ep_order = rng.permutation(train)
        for i in range(0, len(ep_order), args.batch_size):
            b = ep_order[i:i + args.batch_size]
            params, opt_state, _ = step_update(params, opt_state,
                                               f_pre[b], f_post[b])
        val = float(eval_loss(params, f_pre[test], f_post[test]))
        best = min(best, val)
        print(f"epoch {epoch + 1:3d}/{args.epochs} test RMSRE {val:.6e}",
              flush=True)

    print(f"final vs identity baseline: {best:.3e} vs {identity_loss:.3e} "
          f"({'BEATS' if best < identity_loss else 'does NOT beat'} baseline)")
    save_params(args, params,
                {"mode": "offline", "case": args.case,
                 "resolution": args.resolution, "u_lat": args.u_lat,
                 "hidden": args.hidden, "n_pairs": int(len(f_pre)),
                 "test_rmsre": best, "identity_rmsre": identity_loss,
                 **extra_meta}, np)


def run_e2e(args, sim, params, f0, step_bgk, idx, jax, jnp, np,
            make_step, nn_collide_fn, make_trajectory_loss, rollout):
    """Differentiable rollout: gradients through the whole simulation."""
    import optax

    f_start = jnp.array(f0)
    f_ref = rollout(step_bgk, None, f_start, args.rollout_steps)

    step_nn = make_step(sim, nn_collide_fn(sim))
    loss = make_trajectory_loss(sim, step_nn, f_ref)
    value_and_grad = jax.jit(jax.value_and_grad(
        lambda p: loss(p, f_start)))

    opt = optax.adam(args.lr)
    opt_state = opt.init(params)
    history = []
    for it in range(args.iters):
        val, g = value_and_grad(params)
        gnorm = float(optax.global_norm(g))
        assert np.isfinite(val) and np.isfinite(gnorm), "non-finite loss/grad"
        history.append(float(val))
        print(f"iter {it + 1:3d}/{args.iters} rollout RMSRE {val:.6e} "
              f"|grad| {gnorm:.3e}", flush=True)
        upd, opt_state = opt.update(g, opt_state)
        params = optax.apply_updates(params, upd)

    improved = history[-1] < history[0]
    print(f"rollout loss {history[0]:.3e} -> {history[-1]:.3e} "
          f"({'improved' if improved else 'no improvement'}) over "
          f"{args.iters} iters through {args.rollout_steps}-step rollouts")
    save_params(args, params,
                {"mode": "e2e", "case": args.case,
                 "resolution": args.resolution, "u_lat": args.u_lat,
                 "hidden": args.hidden, "tau": sim.tau,
                 "rollout_steps": args.rollout_steps,
                 "loss_history": history}, np)


if __name__ == "__main__":
    main()
