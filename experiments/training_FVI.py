"""Factorized variational inference (F-VI), decoder frozen. One script for every F-VI run of the project.

Every mode works on a set of images: the morphing path (default), or chosen MNIST images
(--data mnist_bin --split val --idxs 0 1 2 ...). The arg --idxs is used to recreate the figure2 of Cremer 
et al: instead of computing all the FVI paremeters both in FFG and in FLow which would be very long 
for the whole MNIST dataset, we can choose the indexs of the images we want to treat, since the figure
only uses a few images of the total amount. 

    --family ffg                     factorized Gaussian, K random starts per image, best start kept
    --family flow --annealing        one flow per image (Figure 2 of Cremer et al., fig2.py)
    --family sharedflow --step A     morphing path only: shared flow T learned together with one base nu_n per image
    --family sharedflow --step B     morphing path only: T frozen, continuation along the path, nu_n warm-started
                                     from nu_{n-1}, forward and backward sweeps

Defaults are those of the runs used in the poster.
"""
import argparse
import os

import torch
import wandb

from grid import make_grid, log_px
from model import Flow2D
from objectives import elbo_ffg_batch, elbo_flow_mc, elbo_shared_flow
from utils import load_dataset, load_run, load_vae

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser()
p.add_argument("--family", type=str, default="ffg", choices=["ffg", "sharedflow", "flow"])
p.add_argument("--step", type=str, default="A", choices=["A", "B"])         # shared flow only
p.add_argument("--data", type=str, default="morph_val0_1_N1000")            # dataset artifact holding {"X", "alpha", ...}
p.add_argument("--split", type=str, default="val")                          # with --data mnist_bin: split of the images
p.add_argument("--idxs", type=int, nargs="+", default=None)                 # with --data mnist_bin: indices of the images
p.add_argument("--sample_size", type=int, default=None)                     # default: 64 (ffg), 32 (shared flow), 50 (flow)
p.add_argument("--steps", type=int, default=None)                           # default: 3000, or 300 per image for step B
p.add_argument("--lr", type=float, default=None)                            # default: 1e-2 (step B), 1e-3 (flow)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--project", type=str, default="PGM")
# ffg on the path
p.add_argument("--n_restarts", type=int, default=20)
p.add_argument("--lr_max", type=float, default=1e-2)
p.add_argument("--lr_min", type=float, default=None)                        # default: lr_max (constant learning rate)
# flows (shared flow step A, one flow per image)
p.add_argument("--n_layers", type=int, default=8)                           # coupling layers
p.add_argument("--hidden_dim_flow", type=int, default=32)                   # hidden width of the coupling networks
p.add_argument("--beta0", type=float, default=None)                         # initial tempering; default: 0.01 (step A), 0 (flow)
p.add_argument("--annealing", action="store_true")                          # flow: temper the likelihood
# shared flow, step A
p.add_argument("--steps_T", type=int, default=5000)
p.add_argument("--lr_T", type=float, default=1e-3)
p.add_argument("--lr_nu", type=float, default=1e-2)
p.add_argument("--weight", type=float, default=1.0)                         # weight of the images with alpha in [0.15, 0.6]
p.add_argument("--anneal_frac_A", type=float, default=0.5)                  # fraction of step A during which beta goes to 1
# shared flow, step B
p.add_argument("--flow_run", type=str, default="optsharedflow_morph_val0_1_N1000_L8_h32_K10_seed0")   # T learned in step A
args = p.parse_args()

mnist = args.data == "mnist_bin"
if mnist and args.idxs is None:
    p.error("--data mnist_bin needs --idxs (indices of the images in --split)")
if args.family == "sharedflow" and mnist:
    p.error("--family sharedflow works on the morphing path only")

S = args.sample_size if args.sample_size is not None else {"ffg": 64, "sharedflow": 32, "flow": 50}[args.family]
B_step = args.family == "sharedflow" and args.step == "B"
steps = args.steps if args.steps is not None else (300 if B_step else 3000)
lr = args.lr if args.lr is not None else (1e-2 if B_step else 1e-3)
beta0 = args.beta0 if args.beta0 is not None else (0.01 if args.family == "sharedflow" else 0.0)
torch.manual_seed(args.seed)

name_vae = "vae_ffg_h100_tanh_seed0"                                         # decoder of the Cremer et al. setting
data_tag = f"mnist_{args.split}{'-'.join(map(str, args.idxs))}" if mnist else args.data
if args.family == "ffg":
    run_name = f"optffg_{data_tag}_initprior_K{args.n_restarts}_seed{args.seed}"
elif args.family == "flow":
    anneal_tag = f"_anneal{beta0}" if args.annealing else ""
    run_name = f"optflow_{data_tag}_L{args.n_layers}_h{args.hidden_dim_flow}{anneal_tag}_seed{args.seed}"
elif args.step == "A":
    run_name = f"optsharedflow_{args.data}_L{args.n_layers}_h{args.hidden_dim_flow}_annA{args.anneal_frac_A}_weight{args.weight}_seed{args.seed}"
else:
    run_name = f"cont_{args.flow_run}_steps{steps}"
config = vars(args) | {"sample_size": S, "steps": steps, "lr": lr, "beta0": beta0, "vae": name_vae,
                       "model": f"fvi_{args.family}" + (f"_step{args.step}" if args.family == "sharedflow" else "")}
run = wandb.init(project=args.project, name=run_name, config=config)

# images and frozen decoder
_, dec = load_vae(name_vae, hidden_dim_enc=[100], hidden_dim_dec=[100], latent_dim=2, act="tanh", input_dim=784)
dec = dec.to(device).requires_grad_(False)                                  # gradients flow through the decoder, not into it
data = load_dataset(args.data)
X = (data[args.split][args.idxs] if mnist else data["X"]).to(device)        # (B, 784)
B = X.shape[0]


def fit_ffg():
    """All images of the path optimized together, every row from a Gaussian of the K different starts"""
    K = args.n_restarts
    lr_min = args.lr_min if args.lr_min is not None else args.lr_max
    XK = X.repeat(K, 1)                                                     # (K * B, 784): each image K times

    mu = torch.randn(K * B, 2, device=device).requires_grad_(True)          # random starts drawn from the prior
    logsig = torch.zeros(K * B, 2, device=device, requires_grad=True)
    opt = torch.optim.Adam([mu, logsig], lr=args.lr_max)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)

    for step in range(steps):
        elbo = elbo_ffg_batch(XK, dec, mu, logsig, S)                       # (K.B, )
        loss = -elbo.sum()                                                  # images are independent
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 10 == 0:
            wandb.log({"neg_elbo_per_image": -elbo.mean().item()}, step=step)

    # final ELBO of each image, averaged over independent estimates to keep memory bounded
    with torch.no_grad():
        final_elbo = torch.stack([elbo_ffg_batch(XK, dec, mu, logsig, S) for _ in range(50)]).mean(0).view(K, B)
        best = final_elbo.argmax(0)                                         # (B,) best start of each image
        idx = best * B + torch.arange(B, device=device)
    return {"mu": mu.detach()[idx].cpu(), "logsig": logsig.detach()[idx].cpu(), "elbo": final_elbo.max(0).values.cpu()}


def fit_sharedflow_A():
    """The shared flow T and one base per image, optimized together, with likelihood tempering."""
    T = Flow2D(n_layers=args.n_layers, hidden=args.hidden_dim_flow).to(device)
    layers = T.layers                                                       # only the coupling layers are used
    mu = torch.randn(B, 2, device=device).requires_grad_(True)              # starts drawn from the prior
    logsig = torch.zeros(B, 2, device=device, requires_grad=True)
    opt = torch.optim.Adam([{"params": layers.parameters(), "lr": args.lr_T}, {"params": [mu, logsig], "lr": args.lr_nu}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps_T, eta_min=1e-5)

    w = torch.ones(B, device=device)                                        # weight 1 everywhere by default
    w[(data["alpha"] >= 0.15) & (data["alpha"] <= 0.6)] = args.weight

    for step in range(args.steps_T):
        beta = min(1.0, beta0 + (1 - beta0) * step / (args.anneal_frac_A * args.steps_T))   # ramp to 1
        elbo = elbo_shared_flow(X=X, dec=dec, layers=layers, mu=mu, logsig=logsig, S=S, beta=beta)
        loss = -(w * elbo).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 10 == 0:
            wandb.log({"stepA_neg_elbo_annealed": -elbo.mean().item(), "beta": beta}, step=step)

    return {"mu": mu.detach().cpu(), "logsig": logsig.detach().cpu(),
            "flow_state": {k: v.cpu() for k, v in T.state_dict().items()},
            "n_layers": args.n_layers, "hidden": args.hidden_dim_flow}


def fit_sharedflow_B():
    """T frozen; nu_n warm-started from nu_{n-1}, forward and backward sweeps optimized together as a batch of 2."""
    prev = load_run(args.flow_run)
    T = Flow2D(n_layers=prev["n_layers"], hidden=prev["hidden"])
    T.load_state_dict(prev["flow_state"])
    layers = T.layers.to(device).requires_grad_(False)
    nu_init = torch.cat([prev["mu"], prev["logsig"]], dim=1)                # step A bases, used only to start the sweeps

    nu_fwd, nu_bwd = torch.empty(B, 4), torch.empty(B, 4)
    nu = torch.stack([nu_init[0], nu_init[-1]]).to(device)                  # (2, 4)
    for n in range(B):
        ids = [n, B - 1 - n]
        mu = nu[:, :2].clone().requires_grad_(True)
        logsig = nu[:, 2:].clone().requires_grad_(True)
        opt = torch.optim.Adam([mu, logsig], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 100)
        for _ in range(steps):
            loss = -elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig, S=S).sum()   # fresh draws
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        nu = torch.cat([mu, logsig], dim=1).detach()
        nu_fwd[n], nu_bwd[B - 1 - n] = nu[0].cpu(), nu[1].cpu()
        if n % 50 == 0:
            with torch.no_grad():
                val = elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig, S=S)
            wandb.log({"image": n, "neg_elbo_fwd": -val[0].item(), "neg_elbo_bwd": -val[1].item()})

    @torch.no_grad()
    def evaluate(nu):
        """ELBO of each image at the given bases, with common random numbers across the two sweeps."""
        torch.manual_seed(1234)
        nu = nu.to(device)
        return torch.stack([elbo_shared_flow(X, dec, layers, nu[:, :2], nu[:, 2:], S=50) for _ in range(10)]).mean(0).cpu()

    elbo_fwd, elbo_bwd = evaluate(nu_fwd), evaluate(nu_bwd)
    print(f"mean ELBO: forward {elbo_fwd.mean():.3f}, backward {elbo_bwd.mean():.3f}")
    return {"nu_fwd": nu_fwd, "nu_bwd": nu_bwd, "elbo_fwd": elbo_fwd, "elbo_bwd": elbo_bwd}


def fit_flow():
    """One flow per image, each started from the prior and optimized on its own, with optional likelihood tempering."""
    states, final_elbo = [], []
    for i in range(B):
        flow = Flow2D(n_layers=args.n_layers, hidden=args.hidden_dim_flow).to(device)
        opt = torch.optim.Adam(flow.parameters(), lr=lr)
        for step in range(steps):
            beta = min(beta0 + 2 * step / steps, 1) if args.annealing else 1   # ramp to 1 over the first half
            loss = -elbo_flow_mc(X[i], dec, flow, S, beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            final_elbo.append(elbo_flow_mc(X[i], dec, flow, 20_000).item())
        states.append({k: v.detach().cpu() for k, v in flow.state_dict().items()})
        wandb.log({"image": i, "final_elbo": final_elbo[-1]})
    return {"states": states, "elbo": torch.tensor(final_elbo), "n_layers": args.n_layers, "hidden": args.hidden_dim_flow}


if args.family == "ffg":
    result, art_type = fit_ffg(), "ffg"
elif args.family == "flow":
    result, art_type = fit_flow(), "flow"
elif args.step == "A":
    result, art_type = fit_sharedflow_A(), "sharedflow"
else:
    result, art_type = fit_sharedflow_B(), "sharedflow_continuation"

# exact log p(x) by quadrature, to report the KL of each image
with torch.no_grad():
    Z, log_prior, log_dA = make_grid(4.0, 400, device=device)
    lpx = torch.cat([log_px(X[i:i + 100], Z, dec, log_prior, log_dA) for i in range(0, B, 100)]).cpu()

out_dir = os.environ.get("OUT_DIR", ".")                                    # on Kaggle: OUT_DIR=/kaggle/working
path = os.path.join(out_dir, f"{run_name}.pt")
torch.save({"alpha": data.get("alpha"), "idxs": args.idxs, "log_px": lpx, **result}, path)
metadata = config
art = wandb.Artifact(name=run_name, type=art_type, metadata=metadata)
art.add_file(path)
run.log_artifact(art)
run.finish()