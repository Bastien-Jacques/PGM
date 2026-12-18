"""Amortization gap of FFG and shared-flow encoders on the morphing path.

For each family, the reference ELBO of an image is the best ELBO known for it: F-VI solutions of the family
(optimal FFG; forward and backward sweeps of the shared flow) and every encoder of the family. The gap of an
encoder is reference - ELBO(encoder), hence nonnegative.
Outputs: a table printed on the console (stiffness, mean gap, gap and KL in the transition zone), the figure
"mean gap versus stiffness" for each family, and a LaTeX table (outputs/figures/table_gap.tex).
The measurements are cached in outputs/gap_ffg_vs_flow.pt (also read by encoder_traj.py); use --recompute
after training new encoders.
Needs: the VAE, the path, the F-VI FFG on the path, step A, step B, and the encoders of both families.
"""
import argparse
import math as m

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import ARCHS, CONT, FFG_PATH, FLOW_T, MORPH, SEEDS, VAE, enc_name
from objectives import elbo_ffg_batch, elbo_shared_flow
from utils import fig_path, load_dataset, load_encoder, load_flow, load_run, load_vae, run_exists, save_run

# settings
archs = ARCHS
families = {"FFG": "ffg", "shared flow": "sharedflow"}                          # label -> family of training_AVI.py
zone = (0.2, 0.6)                                                                # transition region
lim, G = 4.0, 600                                                                # quadrature grid for log p(x)
cache = "gap_ffg_vs_flow"
out = "gap_ffg_vs_flow"

mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.linewidth": 0.8, "axes.labelsize": 9, "legend.fontsize": 7,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300,
})


@torch.no_grad()
def log_px(X, dec, chunk=20000):
    """log p(x) of every image, by quadrature over the latent plane."""
    g = torch.linspace(-lim, lim, G)
    Z1, Z2 = torch.meshgrid(g, g, indexing="xy")
    zz = torch.stack([Z1.flatten(), Z2.flatten()], 1)
    cell = (g[1] - g[0]).item() ** 2
    out_lp = []
    for zc in zz.split(chunk):
        logits = dec(zc)
        ll = X @ F.logsigmoid(logits).T + (1 - X) @ F.logsigmoid(-logits).T
        out_lp.append(ll - 0.5 * (zc ** 2).sum(-1) - m.log(2 * m.pi))
    return torch.logsumexp(torch.cat(out_lp, 1), 1) + m.log(cell)


def steps(nu, X):
    """Slope of x -> nu(x) between consecutive images."""
    return (nu[1:] - nu[:-1]).norm(dim=1) / (X[1:] - X[:-1]).norm(dim=1)


@torch.no_grad()
def compute(args):
    data = load_dataset(MORPH)
    X = data["X"]
    _, dec = load_vae(VAE)
    layers = load_flow(args.flow_run).layers.requires_grad_(False)
    estimator = {"FFG": lambda mu, ls: elbo_ffg_batch(X, dec, mu, ls, S=50),
                 "shared flow": lambda mu, ls: elbo_shared_flow(X, dec, layers, mu, ls, S=50)}

    def elbo_of(fam, nu):
        torch.manual_seed(1234)                                                  # common estimator for every solution
        return torch.stack([estimator[fam](nu[:, :2], nu[:, 2:]) for _ in range(10)]).mean(0)

    # F-VI candidates of each family
    ffg, cont = load_run(args.ffg_run), load_run(args.cont_run)
    cands = {"FFG": [torch.cat([ffg["mu"], ffg["logsig"]], 1)],
             "shared flow": [cont["nu_fwd"], cont["nu_bwd"]]}

    res = {"alpha": data["alpha"], "log_px": log_px(X, dec)}
    for fam in estimator:
        encs, missing = [], []
        for h in archs:
            for s in SEEDS:
                name = enc_name(MORPH, families[fam], h, s, finetuned=True)
                if not run_exists(name):
                    missing.append(name)
                    continue
                enc = load_encoder(name)
                mu, logsig = enc(X)
                nu = torch.cat([mu, logsig], 1)
                encs.append(dict(h=h, seed=s, nu=nu, elbo=elbo_of(fam, nu), kappa=steps(nu, X).max().item()))
                print(f"{fam}, {h}, seed {s}: kappa = {encs[-1]['kappa']:.1f}")
        if missing:
            print(f"{fam}: {len(missing)} encoders not trained, skipped (e.g. {missing[0]})")

        # best-known solution of each image: F-VI candidates and every encoder of the family
        all_nu = torch.stack(cands[fam] + [e["nu"] for e in encs])                # (C, B, 4)
        all_elbo = torch.stack([elbo_of(fam, nu) for nu in cands[fam]] + [e["elbo"] for e in encs])
        best = all_elbo.argmax(0)
        ref_elbo = all_elbo.max(0).values
        ref_nu = all_nu[best, torch.arange(X.shape[0])]
        s_ref = steps(ref_nu, X)
        res[fam] = dict(encs=[{k: v for k, v in e.items() if k != "nu"} | {"gap": ref_elbo - e["elbo"]} for e in encs],
                        ref_elbo=ref_elbo, kappa_star=s_ref.max().item(), kappa_bar=s_ref.mean().item(),
                        D=(ref_nu[1:] - ref_nu[:-1]).norm(dim=1).max().item(),
                        ell=(X[-1] - X[0]).norm().item(), N=X.shape[0] - 1,
                        from_encoder=(best >= len(cands[fam])).float().mean().item())
    save_run(cache, res)
    return res


def main(res):
    alpha = res["alpha"]
    in_zone = (alpha >= zone[0]) & (alpha <= zone[1])
    fams = list(families)

    # summary table, mean and standard deviation over seeds
    print(f"\n{'family':12s} {'arch':16s} {'kappa_hat':>12s} {'gap':>14s} {'gap zone':>14s} {'KL zone':>14s}")
    for fam in fams:
        r = res[fam]
        for h in archs:
            es = [e for e in r["encs"] if e["h"] == h]
            if not es:
                continue
            k = torch.tensor([e["kappa"] for e in es])
            g = torch.stack([e["gap"].mean() for e in es])
            gz = torch.stack([e["gap"][in_zone].mean() for e in es])
            kl = torch.stack([(res["log_px"] - e["elbo"])[in_zone].mean() for e in es])
            print(f"{fam:12s} {str(h):16s} {k.mean():6.1f} ± {k.std():4.1f} {g.mean():7.3f} ± {g.std():5.3f} "
                  f"{gz.mean():7.3f} ± {gz.std():5.3f} {kl.mean():7.3f} ± {kl.std():5.3f}")
        print(f"{fam:12s} kappa* = {r['kappa_star']:.1f}, kappa_bar = {r['kappa_bar']:.2f}, "
              f"kappa*/kappa_bar = {r['kappa_star'] / r['kappa_bar']:.1f}, D = {r['D']:.3f}, "
              f"reference given by an encoder on {100 * r['from_encoder']:.0f}% of the images")

    # mean gap versus stiffness, one panel per family, one colour per depth
    depth_colors = dict(zip([1, 2, 3], plt.cm.Blues(np.linspace(0.45, 1.0, 3))))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, fam in zip(axes, fams):
        r = res[fam]
        ax.set_title(fam, fontsize=9)
        if not r["encs"]:
            continue
        kappa = np.array([e["kappa"] for e in r["encs"]])
        gap = np.array([e["gap"].mean().item() for e in r["encs"]])
        depth = np.array([len(e["h"]) for e in r["encs"]])
        for d, c in depth_colors.items():
            sel = depth == d
            if sel.any():
                ax.scatter(kappa[sel], gap[sel], s=14, color=c, edgecolor="black", linewidth=0.3,
                           label=f"{d} hidden layer{'s' if d > 1 else ''}")
        if fam == "FFG":                                                         # the corridor bound only applies to a jump
            bound = r["D"] / (kappa * r["ell"])
            c_tight = (gap / bound).min()                                         # largest c below every encoder
            kk = np.linspace(kappa.min(), kappa.max(), 200)
            ax.plot(kk, c_tight * r["D"] / (kk * r["ell"]), color="#a50f15", lw=1.0,
                    label=rf"$c\,D/(\hat\kappa\ell)$, $c = {c_tight:.1f}$")
        ax.set_xlabel(r"$\hat\kappa$")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean amortization gap (nats)")
    fig.tight_layout()
    fig.savefig(fig_path(f"{out}_kappa.pdf"), bbox_inches="tight")
    fig.savefig(fig_path(f"{out}_kappa.png"), bbox_inches="tight")
    plt.show()


def table(res):
    """Summary table by family and depth: D, path-mean gap over runs (mean, min, max), largest local gap, mean stiffness."""
    labels = {"FFG": "FFG", "shared flow": "Shared flow"}
    rows = {}                                                            # family -> one row per depth
    for fam in families:
        r = res[fam]
        rows[fam] = []
        for d in (1, 2, 3):
            es = [e for e in r["encs"] if len(e["h"]) == d]
            if not es:
                continue
            mean_gap = torch.stack([e["gap"].mean() for e in es])       # gap averaged over alpha in [0, 1], one per run
            max_gap = torch.stack([e["gap"].max() for e in es])         # largest local gap, one per run
            kappa = torch.tensor([e["kappa"] for e in es])
            rows[fam].append(dict(depth=d, runs=len(es), D=r["D"], mean=mean_gap.mean().item(),
                                  min=mean_gap.min().item(), max=mean_gap.max().item(),
                                  peak=max_gap.max().item(), kappa=kappa.mean().item()))

    # console
    print(f"\n{'family':12s} {'layers':>6s} {'runs':>5s} {'D':>7s} {'mean Gbar':>10s} {'min Gbar':>9s} "
          f"{'max Gbar':>9s} {'max G':>8s} {'mean kappa':>11s}")
    for fam, fam_rows in rows.items():
        for r in fam_rows:
            print(f"{labels[fam]:12s} {r['depth']:6d} {r['runs']:5d} {r['D']:7.3f} {r['mean']:10.3f} {r['min']:9.3f} "
                  f"{r['max']:9.3f} {r['peak']:8.2f} {r['kappa']:11.1f}")

    # LaTeX, with booktabs and multirow
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r"Family & Hidden layers & Runs & $D$ & mean $\bar{\mathcal{G}}_{am}$ & min $\bar{\mathcal{G}}_{am}$ "
             r"& max $\bar{\mathcal{G}}_{am}$ & max $\mathcal{G}_{am}$ & mean $\hat\kappa$ \\",
             r"\midrule"]
    blocks = [(fam, fam_rows) for fam, fam_rows in rows.items() if fam_rows]
    for b, (fam, fam_rows) in enumerate(blocks):
        n = len(fam_rows)
        for i, r in enumerate(fam_rows):
            fam_cell = rf"\multirow{{{n}}}{{*}}{{{labels[fam]}}}" if i == 0 else ""
            d_cell = rf"\multirow{{{n}}}{{*}}{{{r['D']:.2f}}}" if i == 0 else ""
            lines.append(f"{fam_cell} & {r['depth']} & {r['runs']} & {d_cell} & {r['mean']:.2f} & {r['min']:.2f} & "
                         f"{r['max']:.2f} & {r['peak']:.1f} & {r['kappa']:.1f} \\\\")
        if b < len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(fig_path("table_gap.tex"), "w") as f:
        f.write("\n".join(lines))
    print(f"\nLaTeX table written to {fig_path('table_gap.tex')} (needs \\usepackage{{booktabs, multirow}})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ffg_run", default=FFG_PATH, help="F-VI FFG on the path")
    p.add_argument("--flow_run", default=FLOW_T, help="run of step A (shared flow T)")
    p.add_argument("--cont_run", default=CONT, help="run of step B (sweeps)")
    p.add_argument("--recompute", action="store_true", help="ignore the cache")
    args = p.parse_args()
    res = load_run(cache) if run_exists(cache) and not args.recompute else compute(args)
    main(res)
    table(res)
