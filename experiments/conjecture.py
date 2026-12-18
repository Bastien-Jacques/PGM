"""Amortization gap of FFG and shared-flow encoders on the morphing path: best-known reference,
gap versus stiffness for each family, and the summary table. This is the plots that support the conjecture
of the poster."""
import math as m
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import Flow2D
from objectives import elbo_ffg_batch, elbo_shared_flow
from utils import load_dataset, load_encoder, load_run, load_vae

# settings
data_name = "morph_val0_1_N1000"
vae = "vae_ffg_h100_tanh_seed0"
ffg_run = f"optffg_{data_name}_initprior_K20_seed0:v1"                          # F-VI optimum of the FFG
flow_run = f"optsharedflow_{data_name}_L8_h32_K10_seed0"                        # frozen T
cont_run = f"cont_optsharedflow_{data_name}_L8_h32_K10_seed0_steps300"          # F-VI with the shared flow
archs = [[100], [100, 100], [100, 100, 100], [200, 200, 200], [300, 300, 300], [400, 400, 400], [500, 500, 500], 
         [600, 600, 600], [200, 200], [300, 300], [300]]
seeds = range(6)
dims = lambda h: "-".join(map(str, h))
enc_name = {"FFG": lambda h, s: f"enc_{data_name}_ffg_h{dims(h)}_tanh_ft_dec-{vae}_seed{s}",
            "shared flow": lambda h, s: f"enc_{data_name}_sharedflow-K10_h{dims(h)}_tanh_ft_dec-{vae}_seed{s}"}
zone = (0.2, 0.6)                                                                # transition region
lim, G = 4.0, 600                                                                # quadrature grid for log p(x)
cache = "gap_ffg_vs_flow.pt"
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
def compute():
    data = load_dataset(data_name)
    X = data["X"]
    _, dec = load_vae(vae, hidden_dim_enc=[100], hidden_dim_dec=[100], latent_dim=2, act="tanh", input_dim=784)
    prev = load_run(flow_run)
    T = Flow2D(n_layers=prev["n_layers"], hidden=prev["hidden"])
    T.load_state_dict(prev["flow_state"])
    layers = T.layers.requires_grad_(False)
    estimator = {"FFG": lambda mu, ls: elbo_ffg_batch(X, dec, mu, ls, S=50),
                 "shared flow": lambda mu, ls: elbo_shared_flow(X, dec, layers, mu, ls, S=50)}

    def elbo_of(fam, nu):
        torch.manual_seed(1234)                                                  # common estimator for every solution
        return torch.stack([estimator[fam](nu[:, :2], nu[:, 2:]) for _ in range(10)]).mean(0)

    # F-VI candidates of each family
    ffg, cont = load_run(ffg_run), load_run(cont_run)
    cands = {"FFG": [torch.cat([ffg["mu"], ffg["logsig"]], 1)],
             "shared flow": [cont["nu_fwd"], cont["nu_bwd"]]}

    res = {"alpha": data["alpha"], "log_px": log_px(X, dec)}
    for fam in estimator:
        encs = []
        for h in archs:
            for s in seeds:
                enc = load_encoder(enc_name[fam](h, s), hidden_dim_enc=h)
                mu, logsig = enc(X)
                nu = torch.cat([mu, logsig], 1)
                encs.append(dict(h=h, seed=s, nu=nu, elbo=elbo_of(fam, nu), kappa=steps(nu, X).max().item()))
                print(f"{fam}, {h}, seed {s}: kappa = {encs[-1]['kappa']:.1f}")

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
    torch.save(res, cache)
    return res


def main():
    res = torch.load(cache, weights_only=False) if os.path.exists(cache) else compute()
    alpha = res["alpha"]
    in_zone = (alpha >= zone[0]) & (alpha <= zone[1])
    fams = ["FFG", "shared flow"]

    # summary table, mean and standard deviation over seeds
    print(f"\n{'family':12s} {'arch':16s} {'kappa_hat':>12s} {'gap':>14s} {'gap zone':>14s} {'KL zone':>14s}")
    for fam in fams:
        r = res[fam]
        for h in archs:
            es = [e for e in r["encs"] if e["h"] == h]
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
        kappa = np.array([e["kappa"] for e in r["encs"]])
        gap = np.array([e["gap"].mean().item() for e in r["encs"]])
        depth = np.array([len(e["h"]) for e in r["encs"]])
        for d, c in depth_colors.items():
            sel = depth == d
            if sel.any():
                ax.scatter(kappa[sel], gap[sel], s=14, color=c, edgecolor="black", linewidth=0.3,
                           label=f"{d} hidden layer{'s' if d > 1 else ''}")      # opaque points, no alpha: stays vector and light
        if fam == "FFG":                                                         # the corridor bound only applies to a jump
            bound = r["D"] / (kappa * r["ell"])
            c_tight = (gap / bound).min()                                         # largest c below every encoder
            kk = np.linspace(kappa.min(), kappa.max(), 200)
            ax.plot(kk, c_tight * r["D"] / (kk * r["ell"]), color="#a50f15", lw=1.0,
                    label=rf"$c\,D/(\hat\kappa\ell)$, $c = {c_tight:.1f}$")
        ax.set_title(fam, fontsize=9)
        ax.set_xlabel(r"$\hat\kappa$")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean amortization gap (nats)")
    fig.tight_layout()
    fig.savefig(f"{out}_kappa.pdf", bbox_inches="tight")
    fig.savefig(f"{out}_kappa.png", bbox_inches="tight")
    plt.show()


def table():
    """Summary table by family and depth: D, path-mean gap over runs (mean, min, max), largest local gap, mean stiffness."""
    res = torch.load(cache, weights_only=False)
    fams = [("FFG", "FFG"), ("shared flow", "Shared flow")]
    rows = []
    for fam, fam_label in fams:
        r = res[fam]
        for d in (1, 2, 3):
            es = [e for e in r["encs"] if len(e["h"]) == d]
            mean_gap = torch.stack([e["gap"].mean() for e in es])           # gap averaged over alpha in [0, 1], one per run
            max_gap = torch.stack([e["gap"].max() for e in es])             # largest local gap, one per run
            kappa = torch.tensor([e["kappa"] for e in es])
            rows.append(dict(fam=fam_label, depth=d, runs=len(es), D=r["D"],
                             mean=mean_gap.mean().item(), min=mean_gap.min().item(), max=mean_gap.max().item(),
                             peak=max_gap.max().item(), kappa=kappa.mean().item()))

    # console
    print(f"\n{'family':12s} {'layers':>6s} {'runs':>5s} {'D':>7s} {'mean Gbar':>10s} {'min Gbar':>9s} "
          f"{'max Gbar':>9s} {'max G':>8s} {'mean kappa':>11s}")
    for r in rows:
        print(f"{r['fam']:12s} {r['depth']:6d} {r['runs']:5d} {r['D']:7.3f} {r['mean']:10.3f} {r['min']:9.3f} "
              f"{r['max']:9.3f} {r['peak']:8.2f} {r['kappa']:11.1f}")

    # LaTeX, with booktabs and multirow
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r"Family & Hidden layers & Runs & $D$ & mean $\bar{\mathcal{G}}_{am}$ & min $\bar{\mathcal{G}}_{am}$ "
             r"& max $\bar{\mathcal{G}}_{am}$ & max $\mathcal{G}_{am}$ & mean $\hat\kappa$ \\",
             r"\midrule"]
    for i, r in enumerate(rows):
        first = r["depth"] == 1
        fam_cell = rf"\multirow{{3}}{{*}}{{{r['fam']}}}" if first else ""
        d_cell = rf"\multirow{{3}}{{*}}{{{r['D']:.2f}}}" if first else ""
        lines.append(f"{fam_cell} & {r['depth']} & {r['runs']} & {d_cell} & {r['mean']:.2f} & {r['min']:.2f} & "
                     f"{r['max']:.2f} & {r['peak']:.1f} & {r['kappa']:.1f} \\\\")
        if r["depth"] == 3 and i < len(rows) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open("table_gap.tex", "w") as f:
        f.write("\n".join(lines))
    print("\nLaTeX table written to table_gap.tex (needs \\usepackage{booktabs, multirow})")
if __name__ == "__main__":
    main()      