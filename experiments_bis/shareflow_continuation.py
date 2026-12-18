"""Continuation (warm-started sweeps of step B) versus random restarts, for the shared-flow F-VI on the path.

The reference is, for each image, the best of the K random restarts of training_FVI_sharedflow_restarts.py
(same frozen T). Its ELBO is re-estimated here with the estimator of step B (seed 1234, S = 50, 10 repetitions),
so that the three solutions are compared with common random numbers.
Figure: ELBO of each sweep minus the best restart; distance between the parameters of consecutive images
(optimal FFG, best restart, both sweeps); distance between the two sweeps.
Needs: the VAE, the path, step A, the restarts run, step B and the F-VI FFG on the path.
Output: outputs/figures/sharedflow_continuation.png
"""
import argparse

import matplotlib.pyplot as plt
import torch

from config import CONT, FFG_PATH, FLOW_RESTARTS, FLOW_T, MORPH, VAE
from objectives import elbo_shared_flow
from utils import fig_path, load_dataset, load_flow, load_run, load_vae

tau = 5e-3                                                       # floor of the log plots


def steps(nu):
    return (nu[1:] - nu[:-1]).norm(dim=1).clamp(min=tau)


@torch.no_grad()
def best_restart(restarts_run, flow_run):
    """Best restart of each image, and its ELBO with the estimator of step B."""
    rs = load_run(restarts_run)
    X = load_dataset(MORPH)["X"]
    _, dec = load_vae(VAE)
    layers = load_flow(flow_run).layers
    nu_all = torch.cat([rs["mu_all"], rs["logsig_all"]], dim=2)              # (K, B, 4)
    nu_best = nu_all[rs["elbo_all"].argmax(0), torch.arange(X.shape[0])]     # (B, 4)
    torch.manual_seed(1234)
    elbo_best = torch.stack([elbo_shared_flow(X, dec, layers, nu_best[:, :2], nu_best[:, 2:], S=50)
                             for _ in range(10)]).mean(0)
    return nu_best, elbo_best


def main(args):
    c, ffg = load_run(args.cont_run), load_run(args.ffg_run)
    nu_best, elbo_best = best_restart(args.restarts_run, args.flow_run)
    alpha = c["alpha"]
    a_mid = 0.5 * (alpha[1:] + alpha[:-1])
    d_fwd = c["elbo_fwd"] - elbo_best
    d_bwd = c["elbo_bwd"] - elbo_best
    nu_ffg = torch.cat([ffg["mu"], ffg["logsig"]], dim=1)
    gap_fb = (c["nu_fwd"] - c["nu_bwd"]).norm(dim=1)

    print(f"mean ELBO: best restart {elbo_best.mean():.3f}, forward {c['elbo_fwd'].mean():.3f}, "
          f"backward {c['elbo_bwd'].mean():.3f}")
    for name, d in [("forward", d_fwd), ("backward", d_bwd)]:
        print(f"{name}: mean delta {d.mean():+.3f} nats, worst {d.min():+.3f}, "
              f"images with delta < -0.1: {(d < -0.1).sum().item()}")
    for name, nu in [("optimal FFG", nu_ffg), ("best restart", nu_best),
                     ("forward", c["nu_fwd"]), ("backward", c["nu_bwd"])]:
        s = (nu[1:] - nu[:-1]).norm(dim=1)
        print(f"{name}: largest step {s.max():.3f} at alpha = {a_mid[s.argmax()]:.3f}, median step {s.median():.4f}")

    fig, axes = plt.subplots(3, 1, figsize=(6, 7), sharex=True)
    axes[0].axhline(0, color="gray", lw=0.6)
    axes[0].plot(alpha, d_fwd, lw=0.8, label=r"forward ($3 \to 2$)")
    axes[0].plot(alpha, d_bwd, lw=0.8, label=r"backward ($2 \to 3$)")
    axes[0].set_ylabel("ELBO minus best\nrandom restart (nats)")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].semilogy(a_mid, steps(nu_best), color="0.7", lw=0.6, label="best random restart")
    axes[1].semilogy(a_mid, steps(nu_ffg), color="#a50f15", lw=1.0, label="optimal FFG")
    axes[1].semilogy(a_mid, steps(c["nu_fwd"]), lw=0.8, label="shared flow, forward")
    axes[1].semilogy(a_mid, steps(c["nu_bwd"]), lw=0.8, label="shared flow, backward")
    axes[1].set_ylabel(r"$\|\nu_{n+1} - \nu_n\|_2$")
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].semilogy(alpha, gap_fb.clamp(min=tau), lw=0.8, color="k")
    axes[2].set_ylabel(r"$\|\nu^{\rm fwd}_n - \nu^{\rm bwd}_n\|_2$")
    axes[2].set_xlabel(r"$\alpha$")

    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_continuation.png"), dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    p.add_argument("--restarts_run", default=FLOW_RESTARTS, help="run of training_FVI_sharedflow_restarts.py")
    p.add_argument("--flow_run", default=FLOW_T, help="run of step A (shared flow T), the same as for the restarts")
    main(p.parse_args())
