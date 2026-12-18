"""Latent trajectories of several encoders along the morphing path, and their amortization gap.

FFG (--which ffg): trajectories of the encoder means in the latent plane, on top of the endpoint posteriors
(green) and of the optimal FFG (red, two branches separated by its jump). An image is marked when the encoder
leaves it in the corridor between the two branches ("sacrificed" image). Second figure: amortization gap
around alpha_c.
Shared flow (--which flow): same in the base coordinates of the flow, with the F-VI solution of step B (forward
sweep) in red; the gap uses the reference ELBO of plot_gap.py.
Needs: the VAE, the path, the F-VI FFG on the path, the encoders listed below; for the flow, step A, step B
and the cache of plot_gap.py.
Outputs: outputs/figures/encoder_latent.*, encoder_gap.*, encoder_flow_latent.*, encoder_flow_gap.* (.pdf, .png)
"""
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

from config import CONT, FFG_PATH, FLOW_T, MORPH, VAE, enc_name
from grid import make_box_grid, posterior_on_grid
from objectives import elbo_ffg_batch, elbo_shared_flow
from utils import fig_path, load_dataset, load_encoder, load_flow, load_run, load_vae, run_exists

# settings
gap_cache = "gap_ffg_vs_flow"                          # written by plot_gap.py: best-known ELBO of each image
ffg_encoders = [enc_name(MORPH, "ffg", h, 0, finetuned=True) for h in ([300], [100, 100], [100, 100, 100])]
flow_encoders = [enc_name(MORPH, "sharedflow", h, 1, finetuned=True) for h in ([300], [100, 100], [100, 100, 100])]

single_panel = True                                    # True: all encoders on one plot; False: one panel per encoder
a = 0.15                                               # margin of the basins along the jump segment (corridor: a < s < 1 - a)
n_grid = 400                                           # resolution of the background posteriors
margin = 4                                             # margin around the trajectories, in latent units
gap_window = (0.25, 0.5)                               # range of alpha shown in the gap figure
gap_ylim = None                                        # e.g. (0, 120) to share the gap axis between the FFG and flow figures
out = "encoder"                                        # figures saved as encoder_latent.*, encoder_gap.*, encoder_flow_*.*

# paper style
mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.8, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300,
})


def available(names):
    """Encoders of the list that have been trained; the others are reported and skipped."""
    found = [nm for nm in names if run_exists(nm)]
    for nm in set(names) - set(found):
        print(f"missing {nm}: skipped")
    if not found:
        raise SystemExit("none of the encoders of this figure is trained (see README.md)")
    return found


def path_lipschitz(nu, X):
    """Largest slope of x -> nu(x) along the path: max |nu_{i+1} - nu_i| / |x_{i+1} - x_i|, with nu = (mu, log sigma)."""
    return ((nu[1:] - nu[:-1]).norm(dim=1) / (X[1:] - X[:-1]).norm(dim=1)).max().item()


def add_thumbnail(ax, img, xy, offset):
    """Small picture of an image, linked to a point of the latent plane."""
    box = OffsetImage(img.view(28, 28).numpy(), cmap="gray_r", zoom=0.5)
    ab = AnnotationBbox(box, xy, xybox=offset, boxcoords="offset points", frameon=True,
                        pad=0.15, bboxprops=dict(edgecolor="0.6", lw=0.6),
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.6))
    ax.add_artist(ab)


def draw_posteriors(ax, post, g1, g2):
    """Endpoint posteriors in green."""
    for p in post:
        D = p.view(n_grid, n_grid).T.numpy()                              # contourf expects (y, x) indexing
        ax.contourf(g1.numpy(), g2.numpy(), D, levels=D.max() * np.array([0.05, 0.25, 0.5, 0.75, 1.0]),
                    cmap="Greens", alpha=0.5)


def draw_background(ax, post, g1, g2, mu_s, k_jump):
    """Endpoint posteriors in green and the optimal FFG in red, with its two branches."""
    draw_posteriors(ax, post, g1, g2)
    for branch in (mu_s[:k_jump + 1], mu_s[k_jump + 1:]):
        ax.plot(branch[:, 0].numpy(), branch[:, 1].numpy(), color="#a50f15", lw=2.0, zorder=3)
    for k in (k_jump, k_jump + 1):                                       # end of the first branch, start of the second
        ax.plot(*mu_s[k].tolist(), "o", ms=3.5, color="#a50f15", zorder=6)


@torch.no_grad()
def base_posteriors(X_end, dec, layers, a1, b1, a2, b2, chunk=20000):
    """Posteriors of the given images in the base coordinates u of the flow: p(T(u) | x) |det J_T(u)|, up to a constant."""
    g1, g2 = torch.linspace(a1, b1, n_grid), torch.linspace(a2, b2, n_grid)
    U1, U2 = torch.meshgrid(g1, g2, indexing="ij")
    U = torch.stack([U1.flatten(), U2.flatten()], 1)
    out_lp = []
    for u in U.split(chunk):
        z, log_det = u, torch.zeros(u.shape[0])
        for layer in layers:
            z, ld = layer(z)
            log_det = log_det + ld.view(-1)
        logits = dec(z)
        log_lik = X_end @ F.logsigmoid(logits).T + (1 - X_end) @ F.logsigmoid(-logits).T     # (n_images, chunk)
        out_lp.append(log_lik - 0.5 * (z ** 2).sum(-1) + log_det)
    lp = torch.cat(out_lp, 1)
    return torch.exp(lp - lp.max(1, keepdim=True).values), g1, g2


def new_axes(n_trajs):
    if single_panel:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        return fig, [ax] * n_trajs
    fig, axes = plt.subplots(1, n_trajs, figsize=(7.0, 2.2), sharex=True, sharey=True, squeeze=False)
    return fig, list(axes[0])


def plot_ffg(args):
    path = load_dataset(MORPH)
    alpha, X = path["alpha"], path["X"]
    _, dec = load_vae(VAE)

    # optimal FFG, its jump, and the two basins along the jump segment
    ffg = load_run(args.ffg_run)
    mu_s, logsig_s, elbo_s = ffg["mu"], ffg["logsig"], ffg["elbo"]
    nu_s = torch.cat([mu_s, logsig_s], dim=1)
    k_jump = (nu_s[1:] - nu_s[:-1]).norm(dim=1).argmax().item()          # nu* jumps between images k_jump and k_jump + 1
    alpha_c = 0.5 * (alpha[k_jump] + alpha[k_jump + 1]).item()
    nu_minus, nu_plus = nu_s[k_jump], nu_s[k_jump + 1]
    delta = nu_plus - nu_minus

    # every encoder on the path: stiffness, amortization gap, and the images it leaves in the corridor
    trajs = []
    with torch.no_grad():
        for name in available(ffg_encoders):
            enc = load_encoder(name)
            mu_a, logsig_a = enc(X)
            nu_a = torch.cat([mu_a, logsig_a], dim=1)
            lam = path_lipschitz(nu_a, X)
            elbo_a = torch.stack([elbo_ffg_batch(X, dec, mu_a, logsig_a, S=100) for _ in range(20)]).mean(0)
            s = ((nu_a - nu_minus) @ delta) / (delta @ delta)            # position along the jump segment
            inside = (s > a) & (s < 1 - a)                               # strictly between the two basins
            trajs.append(dict(lam=lam, mu=mu_a, gap=elbo_s - elbo_a, inside=inside))
            print(f"{name}: kappa = {lam:.2f}, mean gap = {(elbo_s - elbo_a).mean():.3f} nats, "
                  f"sacrificed images = {int(inside.sum())}")
    trajs.sort(key=lambda t: t["lam"])                                   # colours follow the stiffness
    colors = plt.cm.Blues(np.linspace(0.45, 1.0, len(trajs)))
    label = lambda t: rf"$\hat\kappa = {t['lam']:.1f}$, {int(t['inside'].sum())} images"

    # window covering every trajectory, and the endpoint posteriors on it
    all_mu = torch.cat([mu_s] + [t["mu"] for t in trajs])
    a1, a2 = (all_mu.min(0).values - margin).tolist()
    b1, b2 = (all_mu.max(0).values + margin).tolist()
    with torch.no_grad():
        Z, lp, lda, g1, g2 = make_box_grid(a1, b1, a2, b2, n_grid)
        post = posterior_on_grid(X[[0, -1]], Z, dec, lp, lda)

    # latent trajectories, with one mark per image left in the corridor
    fig, axes = new_axes(len(trajs))
    drawn = set()
    for ax, t, c in zip(axes, trajs, colors):
        if id(ax) not in drawn:                                           # background once per panel
            draw_background(ax, post, g1, g2, mu_s, k_jump)
            drawn.add(id(ax))
        mu_a, inside = t["mu"], t["inside"]
        ax.plot(mu_a[:, 0].numpy(), mu_a[:, 1].numpy(), color=c, lw=1.3, label=label(t))
        ax.plot(mu_a[inside, 0].numpy(), mu_a[inside, 1].numpy(), "o", ms=3.5, color=c,
                mec="black", mew=0.4, zorder=4)                           # one mark per sacrificed image
        if not single_panel:
            ax.set_title(label(t), fontsize=8)
    for ax in set(axes):
        ax.set_xlim(a1, b1); ax.set_ylim(a2, b2); ax.set_aspect("equal")
        ax.set_xlabel("$z_1$")
        ax.spines[["top", "right"]].set_visible(False)
    first = axes[0]
    first.set_ylabel("$z_2$")
    first.plot([], [], color="#a50f15", lw=2.0, label="optimal FFG")
    add_thumbnail(first, X[0], mu_s[0].tolist(), (-22, -22))           # the two images, small
    add_thumbnail(first, X[-1], mu_s[-1].tolist(), (-10, 26))
    if single_panel:
        first.legend(frameon=False, handlelength=1.4, loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(fig_path(f"{out}_latent.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_latent.png"), bbox_inches="tight")

    # amortization gap along the path, zoomed on the region where the encoders switch branch
    fig, axg = plt.subplots(figsize=(3.4, 2.4))
    for t, c in zip(trajs, colors):
        axg.plot(alpha.numpy(), t["gap"].numpy(), color=c, lw=1.5, label=label(t))
    axg.axvline(alpha_c, ls=":", color="0.4", lw=0.9)
    axg.text(alpha_c, 1.02, r"$\alpha_c$", transform=axg.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    axg.set_xlim(*gap_window)
    if gap_ylim is not None:
        axg.set_ylim(*gap_ylim)
    axg.set_xlabel(r"$\alpha$"); axg.set_ylabel("amortization gap (nats)")
    axg.legend(frameon=False, handlelength=1.4, loc="upper left", fontsize=7)
    axg.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path(f"{out}_gap.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_gap.png"), bbox_inches="tight")


def plot_flow(args):
    path = load_dataset(MORPH)
    alpha, X = path["alpha"], path["X"]
    _, dec = load_vae(VAE)

    # frozen T, and the F-VI optimum in the shared-flow family (forward sweep of the continuation)
    layers = load_flow(args.flow_run).layers.requires_grad_(False)
    cont = load_run(args.cont_run)
    mu_s = cont["nu_fwd"][:, :2]
    ffg = load_run(args.ffg_run)
    nu_ffg = torch.cat([ffg["mu"], ffg["logsig"]], dim=1)
    k_c = (nu_ffg[1:] - nu_ffg[:-1]).norm(dim=1).argmax().item()        # alpha_c located by the FFG jump
    alpha_c = 0.5 * (alpha[k_c] + alpha[k_c + 1]).item()

    # best-known ELBO of each image: F-VI sweeps and every A-VI run of the family, from the cache of plot_gap.py
    if not run_exists(gap_cache):
        raise SystemExit("run plot_gap.py first: it writes the reference ELBO used here")
    ref = load_run(gap_cache)["shared flow"]["ref_elbo"]

    # every encoder on the path: stiffness and ELBO, same estimator as the cache
    trajs = []
    with torch.no_grad():
        for name in available(flow_encoders):
            enc = load_encoder(name)
            mu_a, logsig_a = enc(X)
            nu_a = torch.cat([mu_a, logsig_a], dim=1)
            lam = path_lipschitz(nu_a, X)
            torch.manual_seed(1234)
            elbo_a = torch.stack([elbo_shared_flow(X, dec, layers, mu_a, logsig_a, S=50) for _ in range(10)]).mean(0)
            trajs.append(dict(name=name, lam=lam, mu=mu_a, elbo=elbo_a))

    # ELBO*(alpha) = max(F-VI, every A-VI run), so that the gap is nonnegative for every encoder
    elbo_star = torch.stack([ref] + [t["elbo"] for t in trajs]).max(0).values
    for t in trajs:
        t["gap"] = elbo_star - t["elbo"]
        g = t["gap"]
        print(f"{t['name']}: kappa = {t['lam']:.2f}, mean gap = {g.mean():.3f}, largest gap = {g.max():.2f} nats "
              f"at alpha = {alpha[g.argmax()]:.3f}, smallest gap = {g.min():.4f}")
    trajs.sort(key=lambda t: t["lam"])                                   # colours follow the stiffness
    colors = plt.cm.Blues(np.linspace(0.45, 1.0, len(trajs)))
    label = lambda t: rf"$\hat\kappa = {t['lam']:.1f}$"

    # window covering every trajectory, and the endpoint posteriors in base coordinates
    all_mu = torch.cat([mu_s] + [t["mu"] for t in trajs])
    a1, a2 = (all_mu.min(0).values - margin).tolist()
    b1, b2 = (all_mu.max(0).values + margin).tolist()
    post, g1, g2 = base_posteriors(X[[0, -1]], dec, layers, a1, b1, a2, b2)

    # base trajectories: the F-VI optimum has no jump, hence no basins and no corridor
    fig, axes = new_axes(len(trajs))
    drawn = set()
    for ax, t, c in zip(axes, trajs, colors):
        if id(ax) not in drawn:                                           # background once per panel
            draw_posteriors(ax, post, g1, g2)
            ax.plot(mu_s[:, 0].numpy(), mu_s[:, 1].numpy(), color="#a50f15", lw=2.0, zorder=3)
            drawn.add(id(ax))
        ax.plot(t["mu"][:, 0].numpy(), t["mu"][:, 1].numpy(), color=c, lw=1.3, label=label(t))
        if not single_panel:
            ax.set_title(label(t), fontsize=8)
    for ax in set(axes):
        ax.set_xlim(a1, b1); ax.set_ylim(a2, b2); ax.set_aspect("equal")
        ax.set_xlabel(r"$\mu_1$ (base space)")
        ax.spines[["top", "right"]].set_visible(False)
    first = axes[0]
    first.set_ylabel(r"$\mu_2$ (base space)")
    first.plot([], [], color="#a50f15", lw=2.0, label="optimal shared flow")
    add_thumbnail(first, X[0], mu_s[0].tolist(), (-22, -22))           # the two images, small
    add_thumbnail(first, X[-1], mu_s[-1].tolist(), (-10, 26))
    if single_panel:
        first.legend(frameon=False, handlelength=1.4, loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(fig_path(f"{out}_flow_latent.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_flow_latent.png"), bbox_inches="tight")

    # amortization gap ELBO*(alpha) - ELBO_A-VI(alpha), same window as for the FFG
    fig, axg = plt.subplots(figsize=(3.4, 2.4))
    for t, c in zip(trajs, colors):
        axg.plot(alpha.numpy(), t["gap"].numpy(), color=c, lw=1.5, label=label(t))
    axg.axvline(alpha_c, ls=":", color="0.4", lw=0.9)
    axg.text(alpha_c, 1.02, r"$\alpha_c$", transform=axg.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    axg.set_xlim(*gap_window)
    axg.set_ylim(bottom=0)
    if gap_ylim is not None:
        axg.set_ylim(*gap_ylim)
    axg.set_xlabel(r"$\alpha$"); axg.set_ylabel("amortization gap (nats)")
    axg.legend(frameon=False, handlelength=1.4, loc="upper left", fontsize=7)
    axg.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path(f"{out}_flow_gap.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_flow_gap.png"), bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--which", default="both", choices=["ffg", "flow", "both"])
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    p.add_argument("--flow_run", default=FLOW_T, help="run of step A (shared flow T)")
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    args = p.parse_args()
    if args.which in ("ffg", "both"):
        plot_ffg(args)
    if args.which in ("flow", "both"):
        plot_flow(args)
    plt.show()
