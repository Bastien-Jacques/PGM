"""Optimal flow of one image (F-VI): a RealNVP flow (Gaussian base + coupling layers), decoder frozen,
started at the prior N(0, I) and optimized with Adam on the ELBO.

With --annealing, the likelihood is tempered by beta = min(beta0 + 2 step / steps, 1) during the first half
of the optimization, which helps the flow cover both modes of a bimodal posterior (used for fig2.py).
Also computes the exact KL(q_flow || p(z|x)) = log p(x) - ELBO, with log p(x) by quadrature on a grid.
Needs: the VAE and mnist_bin.
Output: outputs/optflow_L{n_layers}_h{hidden}[_anneal{beta0}]_{vae}_{split}{idx}_seed{seed}.pt
"""
import argparse

import torch

from config import VAE
from grid import log_px, make_grid
from model import Flow2D
from objectives import elbo_flow_mc
from utils import Logger, flow_name, load_dataset, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--hidden_dim_flow", type=int, default=32)
p.add_argument("--n_layers", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--sample_size", type=int, default=50)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split", type=str, default="val")
p.add_argument("--idx", type=int, default=0)
p.add_argument("--annealing", action="store_true")
p.add_argument("--beta0", type=float, default=0.0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
run_name = flow_name(args.idx, VAE, args.split, args.n_layers, args.hidden_dim_flow, args.seed,
                     annealing=args.annealing, beta0=args.beta0)
config = vars(args) | {"model": "optimal_flow", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=50)

x = load_dataset("mnist_bin")[args.split][args.idx].to(device)     # (784,)
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)                         # frozen decoder: only the flow is trained

flow = Flow2D(n_layers=args.n_layers, hidden=args.hidden_dim_flow).to(device)   # starts as the prior N(0, I)
optimizer = torch.optim.Adam(flow.parameters(), lr=args.lr)


def beta_schedule(step):
    """Weight of the likelihood: 1 without annealing, linear ramp from beta0 to 1 over the first half otherwise."""
    if not args.annealing:
        return 1
    return min(args.beta0 + 2 * step / args.steps, 1)


for step in range(args.steps):
    beta = beta_schedule(step)
    loss = -elbo_flow_mc(x, dec, flow, args.sample_size, beta)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 10 == 0:
        with torch.no_grad():
            loss_follow = -elbo_flow_mc(x, dec, flow, args.sample_size, beta=1)   # untempered ELBO, to follow
        logger.log({"step": step, "neg_elbo": loss_follow.item(), "neg_elbo_annealed": loss.item(), "beta": beta},
                   step=step)

# final evaluation with many samples, so that the reported ELBO is not noisy
with torch.no_grad():
    final_elbo = elbo_flow_mc(x, dec, flow, 20_000).item()
    Z, log_prior, log_dA = make_grid(4.0, 400, device=device)
    lpx = log_px(x[None], Z, dec, log_prior, log_dA).item()

save_run(run_name, {"flow_state": {k: v.cpu() for k, v in flow.state_dict().items()},
                    "n_layers": args.n_layers, "hidden": args.hidden_dim_flow,
                    "final_elbo": final_elbo, "log_px": lpx, "config": config})
logger.finish({"final_elbo": final_elbo, "kl_flow": lpx - final_elbo})             # KL(q_flow || p(z|x))
