#!/usr/bin/env python
"""Generate a training dataset of pre/post LBGK collision distributions.

Headless port of create_trainset.ipynb.
"""
import argparse
import os

import numpy as np

from lbm.dataset import generate_trainset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int,   default=100_000)
    parser.add_argument("--u-abs-min", type=float, default=1e-15)
    parser.add_argument("--u-abs-max", type=float, default=0.01)
    parser.add_argument("--sigma-min", type=float, default=1e-15)
    parser.add_argument("--sigma-max", type=float, default=5e-4)
    parser.add_argument("--seed",      type=int,   default=None)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--output-name", default="example_dataset.npz")
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    f_pre, f_post, f_eq = generate_trainset(
        args.n_samples,
        u_abs_min=args.u_abs_min, u_abs_max=args.u_abs_max,
        sigma_min=args.sigma_min, sigma_max=args.sigma_max,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    fname = os.path.join(args.output_dir, args.output_name)

    np.savez(fname, f_pre=f_pre, f_post=f_post, f_eq=f_eq)

    print(f"Wrote {args.n_samples} samples to {fname}")


if __name__ == "__main__":
    main()
