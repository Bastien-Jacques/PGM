"""Mean amortization gap on the morphing path against the stiffness of the encoder (FFG family).

For each FFG encoder fine-tuned on the path (every architecture and seed found in outputs/):
- stiffness kappa_hat = max_n |nu(x_{n+1}) - nu(x_n)| / |x_{n+1} - x_n|, with nu = (mu, log sigma);
- mean gap = mean over alpha of ELBO(optimal FFG) - ELBO(encoder).
The dotted curve c D / (kappa ell) is the largest curve of this form below every point, with D the size of the
jump of the optimal FFG and ell = |x_N - x_0|.
The measurements are cached in outputs/gap_vs_kappa_seeds.pt; use --recompute after training new encoders.
Needs: the VAE, the path, the F-VI FFG on the path and the encoders.
Outputs: outputs/figures/gap_vs_kappa_seeds.pdf and .png
"""
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ARCHS, ARCHS_FFG_ONLY, FFG_PATH, MORPH, SEEDS, VAE, enc_name
from objectives import elbo_ffg_batch
from utils import fig_path, load_dataset, load_encoder, load_run, load_vae, run_exists, save_run

# settings
archs = ARCHS + ARCHS_FFG_ONLY
cache = "gap_vs_kappa_seeds"              # measurements are computed once, then reloaded
out = "gap_vs_kappa_seeds"

mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.8, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300,
})


@torch.no_grad()
def measure(ffg_run):
    path = load_dataset(MORPH)
    X = path["X"]
    ell = (X[-1] - X[0]).norm().item()                                   # |x_N - x_0|
    dx = (X[1:] - X[:-1]).norm(dim=1)
    _, dec = load_vae(VAE)

    ffg = load_run(ffg_run)
    nu_s = torch.cat([ffg["mu"], ffg["logsig"]], dim=1)
    D = (nu_s[1:] - nu_s[:-1]).norm(dim=1).max().item()                  # size of the jump of nu*

    points, missing = [], []
    for hidden in archs:
        for seed in SEEDS:
            name = enc_name(MORPH, "ffg", hidden, seed, finetuned=True)
            if not run_exists(name):
                missing.append(name)
                continue
            enc = load_encoder(name)
            mu_a, logsig_a = enc(X)
            nu_a = torch.cat([mu_a, logsig_a], dim=1)
            kappa = ((nu_a[1:] - nu_a[:-1]).norm(dim=1) / dx).max().item()
            elbo_a = torch.stack([elbo_ffg_batch(X, dec, mu_a, logsig_a, S=50) for _ in range(10)]).mean(0)
            gap = (ffg["elbo"] - elbo_a).mean().item()                   # mean gap over alpha in [0, 1]
            points.append(dict(hidden=hidden, seed=seed, kappa=kappa, gap=gap))
            print(f"{str(hidden):18s} seed {seed}: kappa = {kappa:6.1f}, gap = {gap:.3f}")
    if missing:
        print(f"{len(missing)} encoders not trained, skipped (e.g. {missing[0]})")
    return dict(points=points, D=D, ell=ell)


def main(args):
    if run_exists(cache) and not args.recompute:
        res = load_run(cache)
    else:
        res = measure(args.ffg_run)
        save_run(cache, res)
    if not res["points"]:
        raise SystemExit("no encoder found: train them with training_AVI.py (see README.md)")
    kappa = np.array([q["kappa"] for q in res["points"]])
    gap = np.array([q["gap"] for q in res["points"]])
    depth = [len(q["hidden"]) for q in res["points"]]
    D, ell = res["D"], res["ell"]

    # largest constant c such that c * D / (kappa * ell) stays below every measured point
    c = (gap * kappa * ell / D).min()
    grid = np.linspace(kappa.min() * 0.9, kappa.max() * 1.05, 200)

    # one point per trained encoder (architecture and seed), coloured by depth
    depth_color = {1: "#9ecae1", 2: "#3a6fb0", 3: "#1b2a49"}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for k, g, d in zip(kappa, gap, depth):
        ax.plot(k, g, "o", color=depth_color[d], ms=3.5, alpha=0.8, mec="none")
    for d, color in depth_color.items():
        ax.plot([], [], "o", color=color, ms=4, label=f"{d} hidden layer{'s' if d > 1 else ''}")
    ax.plot(grid, c * D / (grid * ell), ls=":", color="0.4", lw=1.0,
            label=rf"$c\,D/(\hat\kappa\,\ell)$, $c = {c:.1f}$ nats")
    ax.set_xlabel(r"encoder stiffness $\hat\kappa$")
    ax.set_ylabel(r"mean amortization gap on $\alpha\in[0,1]$ (nats)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path(f"{out}.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}.png"), bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    p.add_argument("--recompute", action="store_true", help="ignore the cache")
    main(p.parse_args())
