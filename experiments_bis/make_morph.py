"""Morphing path x_alpha = (1 - alpha) x_0 + alpha x_N between two images of a split of mnist_bin.

The path has N + 1 images, alpha = 0, 1/N, ..., 1; its pixels are in [0, 1] (not binary), which the
Bernoulli likelihood accepts. Needs: mnist_bin (MNIST.py).
Output: outputs/morph_{split}{i0}_{iN}_N{N}.pt = {"alpha": (N+1,), "X": (N+1, 784), "i0", "iN", "split"}.
"""
import argparse

import torch

from utils import load_dataset, save_run

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--i0", type=int, default=0)             # first endpoint
p.add_argument("--iN", type=int, default=1)             # second endpoint
p.add_argument("--N", type=int, default=1000)           # number of steps: the path has N + 1 images
p.add_argument("--split", type=str, default="val")
args = p.parse_args()

name = f"morph_{args.split}{args.i0}_{args.iN}_N{args.N}"

X = load_dataset("mnist_bin")[args.split]
x0, xN = X[args.i0], X[args.iN]

# linear interpolation in pixel space, endpoints included
alpha = torch.linspace(0, 1, args.N + 1)                             # (N + 1,)
X_path = (1 - alpha[:, None]) * x0 + alpha[:, None] * xN             # (N + 1, 784)

# the path must start and end exactly at the two dataset images
assert torch.equal(X_path[0], x0) and torch.equal(X_path[-1], xN)

save_run(name, {"alpha": alpha, "X": X_path, "i0": args.i0, "iN": args.iN, "split": args.split})
