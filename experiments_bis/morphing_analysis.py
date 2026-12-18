"""Morphing analysis: the map alpha -> nu*(x_alpha) of the optimal FFG versus an encoder, in the latent plane
and through the W2 distance between neighbouring images.

Figure 1: endpoint posteriors (green), optimal Gaussians along the path (ellipses coloured by alpha), path of
their centres cut at the jumps (blue), path of the encoder means (red, dashed).
Figure 2: amortization gap L(q*) - L(q_amort) along the path, and W2 between consecutive Gaussians.
Needs: the VAE, the path, the F-VI FFG on the path, and an encoder fine-tuned on the path.
Outputs: outputs/figures/morph_latent_{data}.png, morph_w2_{data}.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse

from config import FFG_PATH, MORPH, VAE, enc_name
from grid import make_grid, posterior_on_grid
from objectives import elbo_ffg_batch
from utils import fig_path, load_dataset, load_encoder, load_run, load_vae

# settings
L, n = 6.0, 300                    # grid for the endpoint posteriors
ellipse_every = 50                 # draw one optimal Gaussian every ellipse_every steps
jump_factor = 10.0                 # a step is a jump if its W2 exceeds jump_factor times the median


def w2_neighbours(mu, logsig):
    """W2 between consecutive diagonal Gaussians: sqrt(|mu - mu'|^2 + |sigma - sigma'|^2)."""
    sig = torch.exp(logsig)
    return torch.sqrt(((mu[1:] - mu[:-1]) ** 2).sum(-1) + ((sig[1:] - sig[:-1]) ** 2).sum(-1))


def draw_posterior(ax, g, dens):
    D = dens.view(n, n).T.numpy()                      # contour expects (y, x) indexing
    ax.contour(g.numpy(), g.numpy(), D, levels=D.max() * np.array([0.05, 0.2, 0.5, 0.8]), cmap="Greens", linewidths=1.2)


def main(args):
    path = load_dataset(MORPH)
    alpha, X = path["alpha"], path["X"]
    _, dec = load_vae(VAE)
    enc = load_encoder(args.enc_run)

    # optimal FFG: for each alpha, keep the branch with the larger ELBO (one branch by default)
    runs = [load_run(r) for r in args.ffg_runs]
    elbos = torch.stack([r["elbo"] for r in runs])                     # (branches, N + 1)
    best = elbos.argmax(0)                                             # (N + 1,)
    pick = lambda key: torch.stack([r[key] for r in runs])[best, torch.arange(len(alpha))]
    mu_s, logsig_s = pick("mu"), pick("logsig")                        # (N + 1, 2) each

    # amortized FFG on the same path
    with torch.no_grad():
        mu_a, logsig_a = enc(X)
        print("encoder mu at alpha = 0, 0.5, 1:", mu_a[0].tolist(), mu_a[len(mu_a) // 2].tolist(), mu_a[-1].tolist())
        print("optimal mu at alpha = 0, 1:     ", mu_s[0].tolist(), mu_s[-1].tolist())
        # ELBO of the encoder's Gaussian on every image, averaged over independent estimates
        elbo_a = torch.stack([elbo_ffg_batch(X, dec, mu_a, logsig_a, S=100) for _ in range(20)]).mean(0)
    elbo_s = elbos.max(0).values                                       # ELBO of the selected optimal FFG
    gap = elbo_s - elbo_a                                              # amortization gap along the path
    w2_s = w2_neighbours(mu_s, logsig_s)
    w2_a = w2_neighbours(mu_a, logsig_a)
    a_mid = 0.5 * (alpha[1:] + alpha[:-1])                             # W2 lives between two consecutive images
    alpha_c = a_mid[w2_s.argmax()].item()                              # position of the largest jump of nu*
    print(f"jump at alpha = {alpha_c:.3f}, max amortization gap = {gap.max():.2f} at alpha = {alpha[gap.argmax()]:.3f}")
    jumps = w2_s > jump_factor * w2_s.median()                         # every step large enough to cut the path
    print("jumps of nu* at alpha =", [round(a, 3) for a in a_mid[jumps].tolist()])

    # endpoint posteriors
    with torch.no_grad():
        Z, lp, lda = make_grid(L, n)
        post = posterior_on_grid(X[[0, -1]], Z, dec, lp, lda)
    g = torch.linspace(-L, L, n)

    # latent plane
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_posterior(ax, g, post[0]); draw_posterior(ax, g, post[1])
    cmap = plt.cm.viridis
    for i in range(0, len(alpha), ellipse_every):                       # optimal Gaussians, coloured by alpha
        s = torch.exp(logsig_s[i])
        ax.add_patch(Ellipse(mu_s[i].tolist(), 2 * s[0].item(), 2 * s[1].item(),
                             facecolor=cmap(alpha[i].item()), alpha=0.25, edgecolor="none"))
    segments = np.split(np.arange(len(alpha)), torch.nonzero(jumps).flatten().add(1).tolist())
    for seg in segments:                                                # centre path, cut at the jumps
        ax.plot(mu_s[seg, 0], mu_s[seg, 1], color="tab:blue", lw=1.5)
    ax.plot(mu_a[:, 0], mu_a[:, 1], color="tab:red", lw=1.5, ls="--", label="encoder")
    ax.plot([], [], color="tab:blue", label="optimal FFG")
    sm = plt.cm.ScalarMappable(cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.046, label=r"$\alpha$")
    ax.set_aspect("equal"); ax.legend(fontsize=9)
    ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$")
    plt.savefig(fig_path(f"morph_latent_{MORPH}.png"), dpi=200, bbox_inches="tight")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax1.plot(alpha, gap, color="tab:purple")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_ylabel(r"amortization gap $\mathcal{L}(q^\star) - \mathcal{L}(q_{\mathrm{amort}})$")
    for ax in (ax1, ax2):
        ax.axvline(alpha_c, ls=":", color="gray")        # jump of the optimal FFG
    tau = 5e-3                                           # floor of the plot: variations under tau are flattened
    ax2.semilogy(a_mid, w2_s.clamp(min=tau), label=r"optimal FFG $\nu^\star$")
    ax2.semilogy(a_mid, w2_a.clamp(min=tau), label="encoder", ls="--")
    ax2.set_ylim(bottom=0.8 * tau)
    ax2.set_xlabel(r"$\alpha$"); ax2.set_ylabel(r"$W_2$ between neighbours"); ax2.legend(fontsize=9)
    plt.savefig(fig_path(f"morph_w2_{MORPH}.png"), dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ffg_runs", nargs="+", default=[FFG_PATH], help="F-VI FFG runs on the path (branches)")
    p.add_argument("--enc_run", default=enc_name(MORPH, "ffg", [100, 100, 100], 0, finetuned=True),
                   help="encoder trained on the path")
    main(p.parse_args())
