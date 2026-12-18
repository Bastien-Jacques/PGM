"""Shared-flow F-VI with T frozen and K independent random starts per image (no warm start).

T is the shared flow of step A (training_FVI_sharedflowA.py). For each image, the base (mu, log sigma) is
optimized from K starts drawn from the prior; every start is saved. This is the reference used by the restart
diagnostics of sharedflow_plot.py and by shareflow_continuation.py (warm-started sweeps of step B versus the
best random start). It was the step B of an earlier version of the shared-flow script, before step B used
warm starts.
Needs: the VAE, the path and the run of step A.
Output: outputs/restarts_{flow_run}_K{K}_seed{seed}.pt
        = {"alpha", "mu_all": (K, B, 2), "logsig_all": (K, B, 2), "elbo_all": (K, B), "mu", "logsig", "elbo"}
"""
import argparse

import torch

from config import FLOW_T, MORPH, VAE
from objectives import elbo_shared_flow
from utils import Logger, load_dataset, load_flow, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--flow_run", type=str, default=FLOW_T)          # run of step A holding T
p.add_argument("--data", type=str, default=MORPH)
p.add_argument("--n_restarts", type=int, default=10)
p.add_argument("--steps", type=int, default=3000)               # optimization steps per start
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--sample_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
run_name = f"restarts_{args.flow_run}_K{args.n_restarts}_seed{args.seed}"
config = vars(args) | {"model": "fvi_shared_flow_restarts", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=100)

data = load_dataset(args.data)
X = data["X"].to(device)
B = X.shape[0]
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)
layers = load_flow(args.flow_run).layers.to(device).requires_grad_(False)       # frozen T

K = args.n_restarts
mu_all, logsig_all, elbo_all = [], [], []
for k in range(K):                                              # starts run one after the other to bound memory
    mu = torch.randn(B, 2, device=device).requires_grad_(True)
    logsig = torch.zeros(B, 2, device=device, requires_grad=True)
    opt = torch.optim.Adam([mu, logsig], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr / 100)
    for step in range(args.steps):
        elbo = elbo_shared_flow(X, dec, layers, mu, logsig, args.sample_size)
        loss = -elbo.sum()                                      # images are independent
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 10 == 0:
            logger.log({"restart": k, "step": step, "neg_elbo_per_image": -elbo.mean().item()},
                       step=k * args.steps + step)

    # ELBO of each image at the end of this start, on a less noisy estimate
    with torch.no_grad():
        final = torch.stack([elbo_shared_flow(X, dec, layers, mu, logsig, S=50) for _ in range(10)]).mean(0)
    mu_all.append(mu.detach().cpu())
    logsig_all.append(logsig.detach().cpu())
    elbo_all.append(final.cpu())

mu_all, logsig_all, elbo_all = torch.stack(mu_all), torch.stack(logsig_all), torch.stack(elbo_all)
best = elbo_all.argmax(0)                                      # best start of each image
idx = torch.arange(B)
save_run(run_name, {"alpha": data["alpha"], "mu_all": mu_all, "logsig_all": logsig_all, "elbo_all": elbo_all,
                    "mu": mu_all[best, idx], "logsig": logsig_all[best, idx], "elbo": elbo_all.max(0).values,
                    "config": config})
logger.finish({"mean_elbo_best_start": elbo_all.max(0).values.mean().item()})
