"""True posterior versus the shared-flow q along the morphing path, around the mode switch.

Top row: exact posteriors p(z|x_alpha) for a few values of alpha (green). Next rows: q = T # N(mu, sigma^2)
of the forward and backward sweeps of step B (blue), with KL(q || p(z|x)) = log p(x) - ELBO in the title.
Second figure: KL along the whole path, optimal FFG versus shared flow (best of the two sweeps).
(This code was the second half of experiments/fig2.py.)
Needs: the VAE, the path, step A (T), step B and the F-VI FFG on the path.
Outputs: outputs/figures/sharedflow_vs_true.pdf, outputs/figures/kl_path_ffg_vs_sharedflow.pdf
"""
import argparse
import math as m

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import CONT, FFG_PATH, FLOW_T, MORPH, VAE
from utils import fig_path, load_dataset, load_flow, load_run, load_vae

alphas = [0.20, 0.28, 0.31, 0.33, 0.35, 0.40, 0.50]
G = 800                                   # fine grid resolution
margin = 0.5                              # margin around the posterior mass
levels_rel = [0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]    # contour levels relative to the max density


@torch.no_grad()
def log_joint_grid(X, dec, zz, chunk=20000):
    """log p(x, z) for each image of X on each grid point, computed by chunks of the grid."""
    out = []
    for zc in zz.split(chunk):
        logits = dec(zc)
        ll = X @ F.logsigmoid(logits).T + (1 - X) @ F.logsigmoid(-logits).T
        out.append(ll - 0.5 * (zc ** 2).sum(-1) - m.log(2 * m.pi))
    return torch.cat(out, 1)                                         # (n_images, n_grid)


def grid(lo, hi, G):
    g1, g2 = torch.linspace(lo[0], hi[0], G), torch.linspace(lo[1], hi[1], G)
    Z1, Z2 = torch.meshgrid(g1, g2, indexing="xy")
    cell = (g1[1] - g1[0]) * (g2[1] - g2[0])
    return Z1, Z2, torch.stack([Z1.flatten(), Z2.flatten()], 1), cell.item()


def draw(ax, Z1, Z2, dens, cmap):
    d = dens.numpy()
    ax.contour(Z1.numpy(), Z2.numpy(), d, levels=d.max() * np.array(levels_rel), cmap=cmap, linewidths=1.0)


@torch.no_grad()
def kl_along_path(data, dec, c, ffg, lo=(-4, -4), hi=(4, 4), G=400):
    """KL(q || posterior) = log p(x) - ELBO for every image of the path."""
    _, _, zz, cell = grid(list(lo), list(hi), G)
    log_px = torch.logsumexp(log_joint_grid(data["X"], dec, zz), 1) + m.log(cell)
    kl_flow = log_px - torch.maximum(c["elbo_fwd"], c["elbo_bwd"])
    kl_ffg = log_px - ffg["elbo"]
    return kl_flow, kl_ffg


@torch.no_grad()
def main(args):
    data, c = load_dataset(MORPH), load_run(args.cont_run)
    _, dec = load_vae(VAE)
    T = load_flow(args.flow_run)

    idx = [(data["alpha"] - a).abs().argmin().item() for a in alphas]
    X = data["X"][idx]

    # common window around the mass of the true posteriors
    _, _, zz, _ = grid([-4, -4], [4, 4], 200)
    post = torch.softmax(log_joint_grid(X, dec, zz), 1)
    keep = zz[(post > 1e-4 * post.max(1, keepdim=True).values).any(0)]
    lo, hi = (keep.min(0).values - margin).tolist(), (keep.max(0).values + margin).tolist()

    Z1, Z2, zz, cell = grid(lo, hi, G)
    log_joint = log_joint_grid(X, dec, zz)
    log_px = torch.logsumexp(log_joint, 1) + m.log(cell)
    post = torch.exp(log_joint - log_px[:, None])                    # normalized true posterior densities

    rows = [("True posterior", None, None), ("Shared flow, forward", c["nu_fwd"], c["elbo_fwd"]),
            ("Shared flow, backward", c["nu_bwd"], c["elbo_bwd"])]
    fig, axes = plt.subplots(len(rows), len(alphas), figsize=(2.0 * len(alphas), 2.2 * len(rows)))
    for j, n in enumerate(idx):
        p_true = post[j].view(G, G)
        for i, (name, nu_all, elbo_all) in enumerate(rows):
            ax = axes[i, j]
            draw(ax, Z1, Z2, p_true, "Greens")
            if nu_all is None:
                ax.set_title(rf"$\alpha = {data['alpha'][n]:.2f}$", fontsize=9)
            else:
                T.mu.data, T.logsigma.data = nu_all[n][:2].clone(), nu_all[n][2:].clone()   # base of image n
                draw(ax, Z1, Z2, torch.exp(T.log_prob(zz)).view(G, G), "Blues")
                ax.set_title(f"KL = {log_px[j].item() - elbo_all[n].item():.2f}", fontsize=9)
            ax.set_aspect("equal")
            ax.axis("off")
            if j == 0:
                ax.text(-0.15, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=10, family="serif")
    fig.tight_layout()
    fig.savefig(fig_path("sharedflow_vs_true.pdf"), bbox_inches="tight")

    ffg = load_run(args.ffg_run)
    kl_flow, kl_ffg = kl_along_path(data, dec, c, ffg)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(data["alpha"], kl_ffg, color="#a50f15", lw=1.0, label="optimal FFG")
    ax.plot(data["alpha"], kl_flow, color="#2171b5", lw=1.0, label="shared flow (best of the two sweeps)")
    ax.axhline(m.log(2), color="gray", lw=0.6, ls="--")
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"KL$(q \,\|\, p_\theta(z \mid x))$ (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path("kl_path_ffg_vs_sharedflow.pdf"), bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow_run", default=FLOW_T, help="run of step A (shared flow T)")
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    main(p.parse_args())
