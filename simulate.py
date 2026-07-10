#!/usr/bin/env python
"""Taylor-Green vortex LBM simulation with the collision operator replaced by
a trained neural network (or analytic BGK for reference).

Headless port of lbml_simulation.ipynb.
"""
import argparse
import os


def get_collide(args):

    if args.backend == "bgk":
        from lbm.simulation import bgk_collide
        return bgk_collide(args.tau)

    if args.backend == "tf":
        from tensorflow import keras
        keras.backend.set_floatx('float64')
        from lbm.model_tf import load_model

        model = load_model(args.model)
        return lambda fpre: model.predict(fpre, verbose=args.verbose)

    if args.backend == "torch":
        import torch
        from lbm.model_torch import load_model

        model = load_model(args.model)
        model.eval()

        def collide(fpre):
            with torch.no_grad():
                return model(torch.from_numpy(fpre)).numpy()
        return collide

    raise ValueError(args.backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tf", "torch", "bgk"], default="tf")
    parser.add_argument("--model",  default=None,
                        help="weights file (default: output/<backend>_model.*)")
    parser.add_argument("--nx",     type=int,   default=32)
    parser.add_argument("--ny",     type=int,   default=32)
    parser.add_argument("--niter",  type=int,   default=1000)
    parser.add_argument("--dumpit", type=int,   default=100)
    parser.add_argument("--tau",    type=float, default=1.0)
    parser.add_argument("--u0",     type=float, default=0.01)
    parser.add_argument("--verbose", type=int,  default=0)
    parser.add_argument("--plot-fields", action="store_true",
                        help="also save per-dump velocity-field snapshots")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    if args.model is None:
        args.model = {"tf":    "output/tf_model.weights.h5",
                      "torch": "output/torch_model.pt",
                      "bgk":   None}[args.backend]

    collide = get_collide(args)

    from lbm.simulation import run_simulation, plot_decay, plot_velocity_fields

    dumpfile, mass_err = run_simulation(collide, nx=args.nx, ny=args.ny,
                                        niter=args.niter, dumpit=args.dumpit,
                                        u0=args.u0)

    print(f"Sim ended. Mass err: {mass_err:.3e}")

    os.makedirs(args.output_dir, exist_ok=True)

    dump_path = os.path.join(args.output_dir, f"sim_{args.backend}.npz")
    import numpy as np
    np.savez(dump_path, dumpfile=dumpfile)
    print(f"Saved dump to {dump_path}")

    decay_path = os.path.join(args.output_dir, f"decay_{args.backend}.png")
    plot_decay(dumpfile, args.nx, args.niter, args.dumpit, args.tau, decay_path)
    print(f"Saved decay plot to {decay_path}")

    if args.plot_fields:
        pattern = os.path.join(args.output_dir, f"field_{args.backend}_{{:04d}}.png")
        plot_velocity_fields(dumpfile, args.nx, args.ny, args.niter, args.dumpit, pattern)
        print(f"Saved velocity fields to {pattern}")


if __name__ == "__main__":
    main()
