"""Continuation along the morphing path for the shared-flow F-VI: T frozen, each base warm-started
from the previous image. This is step B of the shared-flow F-VI, with a hot start: the optimization
of nu_n starts at nu_{n-1}, with likelihood tempering inside each image."""
import argparse
import os
import torch
import wandb

from model import Flow2D
from objectives import elbo_shared_flow
from utils import load_dataset, load_run, load_vae

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser()
p.add_argument("--flow_run", type=str, default="optsharedflow_morph_val0_1_N1000_L8_h32_annA0.7_seed0")
p.add_argument("--data", type=str, default="morph_val0_1_N1000")
p.add_argument("--steps", type=int, default=500)                            #optimization steps per image outside the window
p.add_argument("--window_steps", type=float, nargs=2, default=None)         # window on which we add steps
p.add_argument("--steps_zone", type=int, default=1500)                      #amount of steps in the windiw
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--sample_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

torch.manual_seed(args.seed)
name_vae = "vae_ffg_h100_tanh_seed0"
run_name = f"cont_{args.flow_run}_steps{args.steps}_S{args.sample_size}_fixedeps_BFGS"
run = wandb.init(project=args.project, name=run_name, config=vars(args) | {"model": "fvi_shared_flow_continuation"})

# same data, decoder and frozen flow as step A
data = load_dataset(args.data)
X = data["X"].to(device)
B = X.shape[0] #amount of images in the dataset
_, dec = load_vae(name_vae, hidden_dim_enc=[100], hidden_dim_dec=[100], latent_dim=2, act="tanh", input_dim=784)
dec = dec.to(device).requires_grad_(False)

prev = load_run(args.flow_run)
T = Flow2D(n_layers=prev["n_layers"], hidden=prev["hidden"])
T.load_state_dict(prev["flow_state"])
layers = T.layers.to(device).requires_grad_(False)
nu_init = torch.cat([prev["mu"], prev["logsig"]], dim=1)                 # step A bases, used only to start the sweeps

# forward sweep (image n) and backward sweep (image B-1-n) optimized together as a batch of 2
nu_fwd, nu_bwd = torch.empty(B, 4), torch.empty(B, 4)
nu = torch.stack([nu_init[0], nu_init[-1]]).to(device)                   # (2, 4)

eps = torch.randn(args.sample_size, 1, 2, device=device)                 # fixed draws, shared by every image and every step
n_fallback = 0                                                           # images where L-BFGS failed and Adam took over
for n in range(B):
    if args.window_steps is not None:
        steps_n = args.steps_zone if args.window_steps[0] <= data["alpha"][n] <= args.window_steps[1] or args.window_steps[0] <= data["alpha"][B - 1 - n] <= args.window_steps[1] else args.steps
    else:
        steps_n = args.steps
    #more steps for alpha in window
    ids = [n, B - 1 - n]
    mu = nu[:, :2].clone().requires_grad_(True)
    logsig = nu[:, 2:].clone().requires_grad_(True)

    # Optimisation with Adam and scheduler
    """"
    opt = torch.optim.Adam([mu, logsig], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_n, eta_min=args.lr / 100)
    for step in range(steps_n):
        #beta = min(1.0, args.beta0 + (1 - args.beta0) * step / (args.anneal_frac_B * args.steps))
        loss = -elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig, S=args.sample_size, eps=eps).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    nu = torch.cat([mu, logsig], dim=1).detach()
    nu_fwd[n], nu_bwd[B - 1 - n] = nu[0].cpu(), nu[1].cpu()
    if n % 50 == 0:
        with torch.no_grad():
            validation_loss = elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig, S=args.sample_size, eps=eps)
        wandb.log({"image": n, "neg_elbo_fwd": -validation_loss[0].item(), "neg_elbo_bwd": -validation_loss[1].item()})
    """

    #Ooptimisation with BFGS
    steps_n = args.steps #fix the number of steps for BFGS
    opt = torch.optim.LBFGS([mu, logsig], lr=0.1, max_iter=steps_n, tolerance_grad=1e-7,
                            tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig.clamp(-7, 3),
                                 S=args.sample_size, eps=eps).sum()
        loss.backward()
        return loss

    nu_start = torch.cat([mu, logsig], dim=1).detach().clone()
    try:
        opt.step(closure)
    except RuntimeError:                                           # line search blew up: restart this image with Adam
        with torch.no_grad():
            mu.copy_(nu_start[:, :2]); logsig.copy_(nu_start[:, 2:])
        adam = torch.optim.Adam([mu, logsig], lr=args.lr)
        for _ in range(steps_n):
            loss = -elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig.clamp(-7, 3),
                                     S=args.sample_size, eps=eps).sum()
            adam.zero_grad(); loss.backward(); adam.step()
        n_fallback += 1

    nu = torch.cat([mu, logsig.clamp(-7, 3)], dim=1).detach()
    nu_fwd[n], nu_bwd[B - 1 - n] = nu[0].cpu(), nu[1].cpu()
    if n % 50 == 0:
        with torch.no_grad():
            validation_loss = elbo_shared_flow(X=X[ids], dec=dec, layers=layers, mu=mu, logsig=logsig.clamp(-7, 3), S=args.sample_size, eps=eps)
        wandb.log({"image": n, "neg_elbo_fwd": -validation_loss[0].item(), "neg_elbo_bwd": -validation_loss[1].item()})

torch.save({"alpha": data["alpha"], "nu_fwd": nu_fwd, "nu_bwd": nu_bwd}, f"/kaggle/working/{run_name}_nu.pt")

@torch.no_grad()
def evaluate(nu):
    """ELBO of each image at the given bases, with common random numbers across the two sweeps."""
    torch.manual_seed(1234)
    nu = nu.to(device)
    return torch.stack([elbo_shared_flow(X, dec, layers, nu[:, :2], nu[:, 2:], S=50) for _ in range(10)]).mean(0).cpu()

elbo_fwd, elbo_bwd = evaluate(nu_fwd), evaluate(nu_bwd)

print(f"mean ELBO: forward {elbo_fwd.mean():.3f}, backward {elbo_bwd.mean():.3f}")
print(f"Adam fallback on {n_fallback} images out of {B}")

path = f"/kaggle/working/{run_name}.pt"
torch.save({"alpha": data["alpha"], "nu_fwd": nu_fwd, "nu_bwd": nu_bwd,
            "elbo_fwd": elbo_fwd, "elbo_bwd": elbo_bwd}, path)
art = wandb.Artifact(name=run_name, type="sharedflow_continuation", metadata=vars(args))
art.add_file(path)
run.log_artifact(art)
run.finish()