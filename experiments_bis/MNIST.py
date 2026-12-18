"""Statically binarized MNIST.

Each pixel is set to 1 with probability equal to its grey level (fixed seed), which gives a Bernoulli
likelihood for which log p(x|z) is exact. The 60 000 training images are split into 50 000 for training and
10 000 for validation; the 10 000 test images are kept apart.
Output: outputs/mnist_bin.pt = {"train": (50000, 784), "val": (10000, 784), "test": (10000, 784)}.
"""
import torch
from torchvision import datasets

from utils import DATA_DIR, save_run

g = torch.Generator().manual_seed(0)                                # fixed seed

train_raw = datasets.MNIST(DATA_DIR, train=True, download=True)
test_raw = datasets.MNIST(DATA_DIR, train=False, download=True)

X = train_raw.data.float().div(255).view(-1, 784)                   # (60000, 784), values in [0, 1]
X_te = test_raw.data.float().div(255).view(-1, 784)                 # (10000, 784)

X_bin = torch.bernoulli(X, generator=g)                             # P(pixel = 1) = grey level
X_te_bin = torch.bernoulli(X_te, generator=g)

perm = torch.randperm(X.shape[0], generator=g)                      # random permutation of 0, ..., 59999
train_size = 50_000
X_train, X_val = X_bin[perm[:train_size]], X_bin[perm[train_size:]]

save_run("mnist_bin", {"train": X_train, "val": X_val, "test": X_te_bin})
