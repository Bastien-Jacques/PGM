"""Shared-flow F-VI on the morphing path: diagnostics of step B and of the random restarts.

--plots traj:     trajectories of the base means of the forward and backward sweeps (step B), and the distance
                  between the parameters of consecutive images, compared with the optimal FFG.
--plots diff:     ELBO of the forward sweep minus ELBO of the backward sweep, along the path.
--plots restarts: spread of the K random restarts of each image (training_FVI_sharedflow_restarts.py), and a
                  smooth selection among them (Viterbi: total ELBO minus lambda times the length of the path).
--compare A B:    ELBO of the two sweeps of step-B run A minus the best sweep of step-B run B.
Needs: the path, step B, the F-VI FFG on the path; for "restarts", the restarts run.
Outputs: outputs/figures/sharedflow_cont_*.pdf/png, sharedflow_fwd_minus_bwd.png, sharedflow_restart_spread.png,
         sharedflow_smooth_selection.png, sharedflow_compare_runs.png
"""
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from config import CONT, FFG_PATH, FLOW_RESTARTS
from utils import fig_path, load_run

# settings
tau = 5e-3                                                     # floor of the log plots: smaller variations are flattened
out = "sharedflow_cont"
lambdas = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]                      # weight of the path length in the smooth selection

mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.8, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300,
})


def neighbour_distance(nu):
    """Euclidean distance between the parameters (mu, log sigma) of consecutive images."""
    return (nu[1:] - nu[:-1]).norm(dim=1)


def trajectory(ax, mu, a_mid, k_c, cmap, norm):
    """Path of the base means, coloured by alpha, with the position of the FFG jump."""
    points = mu.numpy()[:, None, :]
    segments = np.concatenate([points[:-1], points[1:]], axis=1)          # one segment between consecutive images
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidths=1.4)
    lc.set_array(a_mid.numpy())
    ax.add_collection(lc)
    ax.plot(*mu[0].tolist(), "s", ms=4, color=cmap(norm(0.0)), mec="black", mew=0.5, zorder=5)
    ax.plot(*mu[-1].tolist(), "s", ms=4, color=cmap(norm(1.0)), mec="black", mew=0.5, zorder=5)
    ax.plot(*mu[k_c].tolist(), "o", ms=4.5, color="black", mec="white", mew=0.7, zorder=6)
    ax.annotate(r"$\alpha_c$", mu[k_c].tolist(), xytext=(6, 6), textcoords="offset points", fontsize=8)
    return lc


def plot_traj(cont_run, ffg_run):
    ffg, c = load_run(ffg_run), load_run(cont_run)
    alpha = c["alpha"]
    a_mid = 0.5 * (alpha[1:] + alpha[:-1])                    # distances live between two consecutive images
    nu_ffg = torch.cat([ffg["mu"], ffg["logsig"]], dim=1)
    nu_fwd, nu_bwd = c["nu_fwd"], c["nu_bwd"]
    d_ffg, d_fwd, d_bwd = neighbour_distance(nu_ffg), neighbour_distance(nu_fwd), neighbour_distance(nu_bwd)
    k_c = int(d_ffg.argmax())                                 # crossing, located by the jump of the optimal FFG
    alpha_c = a_mid[k_c].item()
    print(f"alpha_c = {alpha_c:.3f}")
    print(f"largest step: FFG {d_ffg.max():.3f}, forward {d_fwd.max():.3f}, backward {d_bwd.max():.3f}")
    print(f"mean ELBO: forward {c['elbo_fwd'].mean():.2f}, backward {c['elbo_bwd'].mean():.2f}")

    # trajectories of the base means, forward and backward sweeps on the same scale
    cmap, norm = plt.cm.viridis, mpl.colors.Normalize(0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
    for ax, nu, title in [(axes[0], nu_fwd, r"forward ($3 \to 2$)"), (axes[1], nu_bwd, r"backward ($2 \to 3$)")]:
        lc = trajectory(ax, nu[:, :2], a_mid, k_c, cmap, norm)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$\mu_1$ (base space)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$\mu_2$ (base space)")
    both = torch.cat([nu_fwd[:, :2], nu_bwd[:, :2]])
    pad = 0.05 * (both.max(0).values - both.min(0).values)
    axes[0].set_xlim(both[:, 0].min() - pad[0], both[:, 0].max() + pad[0])
    axes[0].set_ylim(both[:, 1].min() - pad[1], both[:, 1].max() + pad[1])
    for ax in axes:
        ax.set_aspect("equal")
    fig.colorbar(lc, ax=axes, fraction=0.03, label=r"$\alpha$")
    fig.savefig(fig_path(f"{out}_base_trajectory.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_base_trajectory.png"), bbox_inches="tight")

    # continuity of the parameters: FFG against the two sweeps of the shared flow
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.semilogy(a_mid.numpy(), d_ffg.clamp(min=tau).numpy(), color="#a50f15", lw=1.3, label="optimal FFG")
    ax.semilogy(a_mid.numpy(), d_fwd.clamp(min=tau).numpy(), color="#1b2a49", lw=0.9, label="shared flow, forward")
    ax.semilogy(a_mid.numpy(), d_bwd.clamp(min=tau).numpy(), color="#6baed6", lw=0.9, label="shared flow, backward")
    ax.axvline(alpha_c, ls=":", color="0.4", lw=0.9)
    ax.text(alpha_c, 1.02, r"$\alpha_c$", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(bottom=0.8 * tau)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\|\nu_{n+1} - \nu_n\|_2$")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path(f"{out}_continuity.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_continuity.png"), bbox_inches="tight")


def elbo_diff(cont_run):
    c = load_run(cont_run)
    alpha, diff = c["alpha"], c["elbo_fwd"] - c["elbo_bwd"]
    zone = (alpha > 0.2) & (alpha < 0.6)
    print(f"largest |difference|: {diff.abs().max():.3f} nats at alpha = {alpha[diff.abs().argmax()]:.3f}")
    print(f"mean |difference| over the transition: {diff[zone].abs().mean():.3f} nats")

    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.axhline(0, color="gray", lw=0.6)
    ax.plot(alpha, diff, lw=0.8, color="k")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("ELBO forward minus\nbackward (nats)")
    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_fwd_minus_bwd.png"), dpi=200, bbox_inches="tight")


def comparison_run(run_a, run_b):
    """Sweeps of step-B run A against the best sweep of step-B run B (e.g. two sample sizes)."""
    a, b = load_run(run_a), load_run(run_b)
    alpha = a["alpha"]
    best_b = torch.maximum(b["elbo_fwd"], b["elbo_bwd"])
    zone = (alpha > 0.2) & (alpha < 0.6)
    for name in ["elbo_fwd", "elbo_bwd"]:
        d = a[name] - best_b
        print(f"A {name[5:]} minus best of B: worst {d.min():+.3f} nats, mean over the transition {d[zone].mean():+.3f}")

    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.axhline(0, color="gray", lw=0.6)
    ax.plot(alpha, a["elbo_fwd"] - best_b, lw=0.8, label="A, forward")
    ax.plot(alpha, a["elbo_bwd"] - best_b, lw=0.8, label="A, backward")
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("ELBO minus best\nsweep of B (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_compare_runs.png"), dpi=200, bbox_inches="tight")


def smooth_selection(nu_all, elbo_all, lam):
    """Restart index for each image maximizing total ELBO minus lam times the total length of the path (Viterbi)."""
    K, B, _ = nu_all.shape
    score = elbo_all[:, 0].clone()                              # best score of a path ending in each restart of image 0
    back = torch.zeros(K, B, dtype=torch.long)
    for n in range(1, B):
        step = torch.cdist(nu_all[:, n - 1], nu_all[:, n])     # (K, K): from restart i of image n-1 to restart j of image n
        cand = score[:, None] - lam * step
        score, back[:, n] = cand.max(0)
        score = score + elbo_all[:, n]
    k = torch.empty(B, dtype=torch.long)
    k[-1] = score.argmax()
    for n in range(B - 1, 0, -1):                              # backtrack the best path
        k[n - 1] = back[k[n], n]
    return k


def restart_diagnostics(restarts_run, ffg_run):
    run, ffg = load_run(restarts_run), load_run(ffg_run)
    nu_all = torch.cat([run["mu_all"], run["logsig_all"]], dim=2).float()     # (K, B, 4)
    elbo_all = run["elbo_all"].float()                                         # (K, B)
    alpha = run["alpha"]
    a_mid = 0.5 * (alpha[1:] + alpha[:-1])
    K, B, _ = nu_all.shape
    idx = torch.arange(B)

    # spread of the K solutions of each image: in parameters, and in ELBO
    spread_nu = (nu_all - nu_all.mean(0)).norm(dim=2).mean(0)                 # (B,)
    spread_elbo = elbo_all.max(0).values - elbo_all.min(0).values             # (B,)
    top2 = elbo_all.topk(2, dim=0).values
    margin = top2[0] - top2[1]                                                 # how decisive the choice of the best restart is
    print(f"median over images: parameter spread {spread_nu.median():.3f}, ELBO range {spread_elbo.median():.3f} nats, "
          f"best-minus-second {margin.median():.4f} nats")

    fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True)
    axes[0].plot(alpha, spread_nu, lw=0.8)
    axes[0].set_ylabel("spread of the\nK solutions (params)")
    axes[1].semilogy(alpha, spread_elbo.clamp(min=tau), lw=0.8)
    axes[1].set_ylabel("ELBO range over\nthe K solutions (nats)")
    axes[2].semilogy(alpha, margin.clamp(min=tau), lw=0.8)
    axes[2].set_ylabel("best minus second\nrestart (nats)")
    axes[2].set_xlabel(r"$\alpha$")
    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_restart_spread.png"), dpi=200, bbox_inches="tight")

    # smooth selection among the restarts, for several weights of the path length
    k_best = elbo_all.argmax(0)
    best_elbo = elbo_all[k_best, idx]
    selections = {}
    for lam in lambdas:
        k = smooth_selection(nu_all, elbo_all, lam)
        nu_sel = nu_all[k, idx]
        steps = (nu_sel[1:] - nu_sel[:-1]).norm(dim=1)
        lost = best_elbo - elbo_all[k, idx]
        selections[lam] = steps
        print(f"lambda = {lam:5.2f}: largest step {steps.max():.3f}, median step {steps.median():.4f}, "
              f"mean ELBO lost {lost.mean():.4f} nats, worst image {lost.max():.3f} nats")

    # continuity of the smooth selections against the optimal FFG
    nu_ffg = torch.cat([ffg["mu"], ffg["logsig"]], dim=1)
    d_ffg = (nu_ffg[1:] - nu_ffg[:-1]).norm(dim=1)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.semilogy(a_mid, d_ffg.clamp(min=tau), color="#a50f15", lw=1.0, label="optimal FFG")
    for lam in [lambdas[0], lambdas[-1]]:
        ax.semilogy(a_mid, selections[lam].clamp(min=tau), lw=0.8, label=rf"shared flow, $\lambda = {lam}$")
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\|\nu_{n+1} - \nu_n\|_2$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_smooth_selection.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plots", nargs="+", default=["traj", "diff", "restarts"], choices=["traj", "diff", "restarts"])
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    p.add_argument("--restarts_run", default=FLOW_RESTARTS, help="run of training_FVI_sharedflow_restarts.py")
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="compare two step-B runs")
    args = p.parse_args()
    if "traj" in args.plots:
        plot_traj(args.cont_run, args.ffg_run)
    if "diff" in args.plots:
        elbo_diff(args.cont_run)
    if "restarts" in args.plots:
        restart_diagnostics(args.restarts_run, args.ffg_run)
    if args.compare:
        comparison_run(*args.compare)
    plt.show()
