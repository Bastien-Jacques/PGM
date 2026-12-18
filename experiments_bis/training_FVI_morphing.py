"""F-VI on every image of a dataset (a morphing path), decoder frozen, FFG or flow family.

FFG: for each image, free parameters (mu, log sigma) optimized from K random starts drawn from the prior;
the start with the largest final ELBO is kept. All the images are optimized together (their ELBOs are
independent); the K starts are run one after the other to bound memory.
Flow: one flow per image, each a fresh copy of the starting flow (prior, or a flow run given by --init),
optimized on its own. Not used by the analysis scripts.
Needs: the VAE and the path (make_morph.py).
Output: outputs/opt{family}_{data}_init{tag}_K{K}_seed{seed}.pt = {"alpha", "mu", "logsig", "elbo"} for the FFG.
"""
import argparse
import copy

import torch

from config import MORPH, VAE
from model import Flow2D
from objectives import elbo_ffg_batch, elbo_flow_mc
from utils import Logger, load_dataset, load_flow, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--family", type=str, default="ffg", choices=["ffg", "flow"])
p.add_argument("--data", type=str, default=MORPH)                  # dataset holding {"X", "alpha", ...}
p.add_argument("--n_restarts", type=int, default=20)               # K random starts (FFG only)
p.add_argument("--init", type=str, default="prior")                # flow only: "prior", or the name of a flow run to start from
p.add_argument("--latent_dim", type=int, default=2)
p.add_argument("--lr_max", type=float, default=None)               # default: 1e-2 for ffg, 1e-3 for flow
p.add_argument("--lr_min", type=float, default=None)               # end of the cosine schedule (FFG); default 0
p.add_argument("--steps", type=int, default=None)                  # default: 3000 for ffg, 1500 for flow
p.add_argument("--sample_size", type=int, default=64)
p.add_argument("--n_layers", type=int, default=8)                  # flow only, used when starting from the prior
p.add_argument("--hidden_dim_flow", type=int, default=32)          # flow only, used when starting from the prior
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

lr_max = args.lr_max if args.lr_max is not None else {"ffg": 1e-2, "flow": 1e-3}[args.family]
lr_min = args.lr_min if args.lr_min is not None else 0.0
steps = args.steps if args.steps is not None else {"ffg": 3000, "flow": 1500}[args.family]
torch.manual_seed(args.seed)

init_tag = "prior" if args.init == "prior" else args.init.split("_")[-2]     # e.g. "val0" for ..._val0_seed0
run_name = f"opt{args.family}_{args.data}_init{init_tag}_K{args.n_restarts}_seed{args.seed}"
config = vars(args) | {"lr_max": lr_max, "lr_min": lr_min, "steps": steps, "model": f"optimal_{args.family}", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=100)

# images of the path and frozen decoder
data = load_dataset(args.data)
X = data["X"].to(device)                                               # (B, 784)
B = X.shape[0]
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)


def fit_ffg():
    """Every image from K random starts; keeps the best start of each image."""
    K = args.n_restarts
    mus, logsigs, elbos = [], [], []
    for k in range(K):
        mu = torch.randn(B, args.latent_dim, device=device).requires_grad_(True)   # random start drawn from the prior
        logsig = torch.zeros(B, args.latent_dim, device=device, requires_grad=True)
        opt = torch.optim.Adam([mu, logsig], lr=lr_max)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)

        for step in range(steps):
            elbo = elbo_ffg_batch(X, dec, mu, logsig, args.sample_size)          # (B,)
            loss = -elbo.sum()                                                # images are independent
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            if step % 10 == 0:
                logger.log({"restart": k, "step": step, "neg_elbo_per_image": -elbo.mean().item()},
                           step=k * steps + step)

        # final ELBO of each image, averaged over independent estimates
        with torch.no_grad():
            final = torch.stack([elbo_ffg_batch(X, dec, mu, logsig, args.sample_size) for _ in range(50)]).mean(0)
        mus.append(mu.detach().cpu())
        logsigs.append(logsig.detach().cpu())
        elbos.append(final.cpu())

    elbos = torch.stack(elbos)                                                # (K, B)
    best = elbos.argmax(0)                                                    # (B,) best start of each image
    idx = torch.arange(B)
    return {"mu": torch.stack(mus)[best, idx], "logsig": torch.stack(logsigs)[best, idx],
            "elbo": elbos.max(0).values}


def fit_flow():
    """One flow per image, each a fresh copy of the starting flow, optimized on its own."""
    flow0 = Flow2D(n_layers=args.n_layers, hidden=args.hidden_dim_flow) if args.init == "prior" else load_flow(args.init)
    flow0 = flow0.to(device)

    states, final_elbo = [], []
    for i in range(B):
        flow = copy.deepcopy(flow0)                                   # same starting point for every image
        opt = torch.optim.Adam(flow.parameters(), lr=lr_max)
        for step in range(steps):
            loss = -elbo_flow_mc(X[i], dec, flow, args.sample_size)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            final_elbo.append(elbo_flow_mc(X[i], dec, flow, 20_000).item())
        states.append({k: v.detach().cpu() for k, v in flow.state_dict().items()})
        logger.log({"image": i, "final_elbo": final_elbo[-1]})
    return {"states": states, "elbo": torch.tensor(final_elbo),
            "n_layers": len(flow0.layers), "hidden": flow0.layers[0].net[0].out_features}


result = fit_ffg() if args.family == "ffg" else fit_flow()
save_run(run_name, {"alpha": data["alpha"], **result, "config": config})
logger.finish({"mean_elbo": result["elbo"].mean().item()})
