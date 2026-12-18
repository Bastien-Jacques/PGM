"""Optimal FFG of one image (F-VI): free parameters (mu, log sigma) of a diagonal Gaussian, decoder frozen,
started at the prior N(0, I) and optimized with Adam on the ELBO.

Also computes log p(x) by quadrature on a grid, hence the exact KL(q*_FFG || p(z|x)) = log p(x) - ELBO.
Needs: the VAE and mnist_bin. Output: outputs/optffg_{vae}_{split}{idx}_seed{seed}.pt = {"idx", "mu", "logsig", ...}
"""
import argparse

import torch

from config import VAE
from grid import log_px, make_grid
from objectives import elbo_ffg
from utils import Logger, load_dataset, load_vae, optffg_name, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--idx", type=int, default=0)                      # index of the image in the split
p.add_argument("--latent_dim", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--sample_size", type=int, default=64)
p.add_argument("--split", type=str, default="val")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
run_name = optffg_name(args.idx, VAE, args.split, args.seed)
config = vars(args) | {"model": "optimal_ffg", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=50)

# data and frozen decoder
x = load_dataset("mnist_bin")[args.split][args.idx].to(device)      # (784,)
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)                         # gradients flow through the decoder, not into it

# free variational parameters of this image, initialized at the prior N(0, I)
mu = torch.zeros(args.latent_dim, device=device, requires_grad=True)
logsig = torch.zeros(args.latent_dim, device=device, requires_grad=True)
optimizer = torch.optim.Adam([mu, logsig], lr=args.lr)

for step in range(args.steps):
    loss = -elbo_ffg(x, dec, mu, logsig, args.sample_size)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 10 == 0:
        logger.log({"step": step, "neg_elbo": loss.item()}, step=step)

with torch.no_grad():
    final_elbo = torch.stack([elbo_ffg(x, dec, mu, logsig, S=1000) for _ in range(20)]).mean().item()
    Z, log_prior, log_dA = make_grid(4.0, 400, device=device)
    lpx = log_px(x[None], Z, dec, log_prior, log_dA).item()

save_run(run_name, {"idx": args.idx, "mu": mu.detach().cpu(), "logsig": logsig.detach().cpu(),
                    "final_elbo": final_elbo, "log_px": lpx, "config": config})
logger.finish({"final_elbo": final_elbo, "log_px": lpx, "kl": lpx - final_elbo})   # KL(q* || p(z|x)) = log p(x) - ELBO
