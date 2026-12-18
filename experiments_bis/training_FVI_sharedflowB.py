"""Shared-flow F-VI, step B: continuation along the morphing path with T frozen.

The base of image n is optimized starting from the solution of image n - 1 (warm start). Two sweeps are run
together as a batch of 2: forward (n = 0, 1, ..., B-1) and backward (n = B-1, ..., 0). The sweeps start from the
bases of step A at the two endpoints. Each image is optimized with L-BFGS (strong Wolfe line search); if the
line search fails, the image is restarted from its warm start with Adam.
The final ELBO of each image is estimated with common random numbers (seed 1234, S = 50, 10 repetitions).
Needs: the VAE, the path and the run of step A.
Output: outputs/cont_{flow_run}_steps{steps}_S{S}_BFGS.pt = {"alpha", "nu_fwd", "nu_bwd", "elbo_fwd", "elbo_bwd"},
        with nu = (mu_1, mu_2, log sigma_1, log sigma_2) of shape (B, 4).
"""
import argparse

import torch

from config import FLOW_T, MORPH, VAE
from objectives import elbo_shared_flow
from utils import Logger, load_dataset, load_flow, load_run, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--flow_run", type=str, default=FLOW_T)          # run of step A holding T
p.add_argument("--data", type=str, default=MORPH)
p.add_argument("--steps", type=int, default=500)                # L-BFGS iterations per image (max_iter)
p.add_argument("--lr", type=float, default=1e-2)                # Adam fallback only
p.add_argument("--sample_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
run_name = f"cont_{args.flow_run}_steps{args.steps}_S{args.sample_size}_BFGS"
config = vars(args) | {"model": "fvi_shared_flow_continuation", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=2)

# same data, decoder and frozen flow as step A
data = load_dataset(args.data)
X = data["X"].to(device)
B = X.shape[0]                                                  # number of images of the path
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)

prev = load_run(args.flow_run)
layers = load_flow(args.flow_run).layers.to(device).requires_grad_(False)
nu_init = torch.cat([prev["mu"], prev["logsig"]], dim=1)        # step A bases, used only to start the sweeps

# forward sweep (image n) and backward sweep (image B-1-n) optimized together as a batch of 2
nu_fwd, nu_bwd = torch.empty(B, 4), torch.empty(B, 4)
nu = torch.stack([nu_init[0], nu_init[-1]]).to(device)          # (2, 4)


def neg_elbo(ids, mu, logsig):
    """Sum of the two negative ELBOs; log sigma is clamped to [-7, 3] for stability."""
    return -elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig.clamp(-7, 3),
                             S=args.sample_size).sum()


n_fallback = 0                                                  # images where L-BFGS failed and Adam took over
for n in range(B):
    ids = [n, B - 1 - n]
    mu = nu[:, :2].clone().requires_grad_(True)                 # warm start: solution of the previous image
    logsig = nu[:, 2:].clone().requires_grad_(True)

    opt = torch.optim.LBFGS([mu, logsig], lr=0.1, max_iter=args.steps, tolerance_grad=1e-7,
                            tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = neg_elbo(ids, mu, logsig)
        loss.backward()
        return loss

    nu_start = torch.cat([mu, logsig], dim=1).detach().clone()
    try:
        opt.step(closure)
    except RuntimeError:                                        # line search blew up: restart this image with Adam
        with torch.no_grad():
            mu.copy_(nu_start[:, :2])
            logsig.copy_(nu_start[:, 2:])
        adam = torch.optim.Adam([mu, logsig], lr=args.lr)
        for _ in range(args.steps):
            loss = neg_elbo(ids, mu, logsig)
            adam.zero_grad()
            loss.backward()
            adam.step()
        n_fallback += 1

    nu = torch.cat([mu, logsig.clamp(-7, 3)], dim=1).detach()
    nu_fwd[n], nu_bwd[B - 1 - n] = nu[0].cpu(), nu[1].cpu()
    if n % 50 == 0:
        with torch.no_grad():
            e = elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig.clamp(-7, 3), S=args.sample_size)
        logger.log({"image": n, "neg_elbo_fwd": -e[0].item(), "neg_elbo_bwd": -e[1].item()})


@torch.no_grad()
def evaluate(nu):
    """ELBO of each image at the given bases, with common random numbers across the two sweeps."""
    torch.manual_seed(1234)
    nu = nu.to(device)
    return torch.stack([elbo_shared_flow(X, dec, layers, nu[:, :2], nu[:, 2:], S=50) for _ in range(10)]).mean(0).cpu()


elbo_fwd, elbo_bwd = evaluate(nu_fwd), evaluate(nu_bwd)
print(f"mean ELBO: forward {elbo_fwd.mean():.3f}, backward {elbo_bwd.mean():.3f}")
print(f"Adam fallback on {n_fallback} images out of {B}")

save_run(run_name, {"alpha": data["alpha"], "nu_fwd": nu_fwd, "nu_bwd": nu_bwd,
                    "elbo_fwd": elbo_fwd, "elbo_bwd": elbo_bwd, "n_fallback": n_fallback, "config": config})
logger.finish({"mean_elbo_fwd": elbo_fwd.mean().item(), "mean_elbo_bwd": elbo_bwd.mean().item()})
