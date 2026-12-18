"""Shared-flow F-VI, step A: learns the shared flow T.

Family: q_n = T # N(mu_n, sigma_n^2), with one base (mu_n, log sigma_n) per image and the coupling layers T
shared by all the images of the path. Step A optimizes T and the bases together, with likelihood tempering
(beta goes from beta0 to 1 over the first anneal_frac_A of the steps) and a larger weight on the images with
alpha in [0.15, 0.6], where the posterior changes mode. In step B (training_FVI_sharedflowB.py) T is frozen and
the bases are optimized again with warm starts.
Needs: the VAE and the path (make_morph.py).
Output: outputs/optsharedflow_{data}_L{n_layers}_h{hidden}_annA{frac}_weight{w}_seed{seed}.pt
        = {"alpha", "mu", "logsig", "flow_state", "n_layers", "hidden"}
"""
import argparse

import torch

from config import MORPH, VAE
from model import Flow2D
from objectives import elbo_shared_flow
from utils import Logger, load_dataset, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", type=str, default=MORPH)
p.add_argument("--n_layers", type=int, default=8)               # number of coupling layers of T
p.add_argument("--hidden_dim_flow", type=int, default=32)       # hidden size of the coupling networks
p.add_argument("--steps_T", type=int, default=5000)             # optimization steps of step A
p.add_argument("--lr_T", type=float, default=1e-3)
p.add_argument("--weight", type=float, default=3.0)             # weight of the images with alpha in [0.15, 0.6]
p.add_argument("--lr_nu", type=float, default=1e-2)
p.add_argument("--beta0", type=float, default=0.01)             # initial likelihood tempering
p.add_argument("--anneal_frac_A", type=float, default=0.5)      # fraction of the steps over which beta reaches 1
p.add_argument("--sample_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
run_name = (f"optsharedflow_{args.data}_L{args.n_layers}_h{args.hidden_dim_flow}"
            f"_annA{args.anneal_frac_A}_weight{args.weight}_seed{args.seed}")
config = vars(args) | {"model": "fvi_shared_flow", "vae": VAE}
logger = Logger(run_name, config, args.wandb, args.project, print_every=50)

data = load_dataset(args.data)
X = data["X"].to(device)                                       # (B, 784)
B = X.shape[0]
_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)

# the shared flow T and one base per image, optimized together
T = Flow2D(n_layers=args.n_layers, hidden=args.hidden_dim_flow).to(device)
layers = T.layers                                              # only the coupling layers are used; T's own base is ignored
mu = torch.randn(B, 2, device=device).requires_grad_(True)     # starts drawn from the prior
logsig = torch.zeros(B, 2, device=device, requires_grad=True)
opt = torch.optim.Adam([{"params": layers.parameters(), "lr": args.lr_T}, {"params": [mu, logsig], "lr": args.lr_nu}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps_T, eta_min=1e-5)

w = torch.ones(B, device=device)                               # weight of each image in the loss
w[(data["alpha"] >= 0.15) & (data["alpha"] <= 0.6)] = args.weight

for step in range(args.steps_T):
    beta = min(1.0, args.beta0 + (1 - args.beta0) * step / (args.anneal_frac_A * args.steps_T))
    elbo = elbo_shared_flow(X=X, dec=dec, layers=layers, mu=mu, logsig=logsig, S=args.sample_size, beta=beta)
    loss = -(w * elbo).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 10 == 0:
        logger.log({"step": step, "stepA_neg_elbo_annealed": -elbo.mean().item(), "beta": beta}, step=step)

save_run(run_name, {"alpha": data["alpha"], "mu": mu.detach().cpu(), "logsig": logsig.detach().cpu(),
                    "flow_state": {k: v.cpu() for k, v in T.state_dict().items()},
                    "n_layers": args.n_layers, "hidden": args.hidden_dim_flow, "config": config})
logger.finish()
