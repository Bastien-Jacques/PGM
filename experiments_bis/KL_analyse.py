"""KL(q || true posterior) along the morphing path, for the shared-flow F-VI (two sweeps) and the optimal FFG.

KL = log p(x) - ELBO, with log p(x) computed by quadrature over the latent plane.
Needs: the VAE, the path, step B and the F-VI FFG on the path. Output: outputs/figures/kl_along_path.png
"""
import argparse
import math as m

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from config import CONT, FFG_PATH, MORPH, VAE
from utils import fig_path, load_dataset, load_run, load_vae

lim, G = 4.0, 600                                       # quadrature grid on [-lim, lim]^2


@torch.no_grad()
def log_px(X, dec, chunk=20000):
    """log p(x) for every image of X, by quadrature over the latent plane."""
    g = torch.linspace(-lim, lim, G)
    Z1, Z2 = torch.meshgrid(g, g, indexing="xy")
    zz = torch.stack([Z1.flatten(), Z2.flatten()], 1)
    cell = (g[1] - g[0]).item() ** 2
    out = []
    for zc in zz.split(chunk):
        logits = dec(zc)
        ll = X @ F.logsigmoid(logits).T + (1 - X) @ F.logsigmoid(-logits).T
        out.append(ll - 0.5 * (zc ** 2).sum(-1) - m.log(2 * m.pi))
    return torch.logsumexp(torch.cat(out, 1), 1) + m.log(cell)


def main(args):
    data = load_dataset(MORPH)
    _, dec = load_vae(VAE)
    c, ffg = load_run(args.cont_run), load_run(args.ffg_run)
    lpx = log_px(data["X"], dec)
    kl_fwd, kl_bwd, kl_ffg = lpx - c["elbo_fwd"], lpx - c["elbo_bwd"], lpx - ffg["elbo"]
    print(f"KL at alpha = 0: forward {kl_fwd[0]:.3f}, backward {kl_bwd[0]:.3f}")
    print(f"KL at alpha = 1: forward {kl_fwd[-1]:.3f}, backward {kl_bwd[-1]:.3f}")
    print(f"largest KL: forward {kl_fwd.max():.2f}, backward {kl_bwd.max():.2f}, FFG {kl_ffg.max():.2f} nats")

    alpha = data["alpha"]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(alpha, kl_ffg, color="#a50f15", lw=1.0, label="optimal FFG")
    ax.plot(alpha, kl_fwd, color="#1b2a49", lw=0.8, label="shared flow, forward")
    ax.plot(alpha, kl_bwd, color="#6baed6", lw=0.8, label="shared flow, backward")
    ax.axhline(m.log(2), color="gray", lw=0.6, ls="--")
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"KL$(q \,\|\, p_\theta(z \mid x))$ (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path("kl_along_path.png"), dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    main(p.parse_args())
