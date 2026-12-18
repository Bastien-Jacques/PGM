"""Original images versus reconstructions of the 2D-latent VAE, with the amortized FFG or the optimal flow.

How to read the plot:
- first row: the original binarized images;
- "grey, z = mu" (ffg only): decoded mean sigma(dec(mu)) at the centre of the encoder's Gaussian;
- "grey, z ~ q": one latent code drawn from q (encoder Gaussian or optimal flow), decoded mean sigma(dec(z));
- "sample": binary image drawn from p(x|z), each pixel black with probability sigma(dec(z)).
Needs: the VAE and mnist_bin; for --family flow, one run of training_FVI_Flow.py (without --annealing) per image.
Output: outputs/figures/recon_{family}_{vae}_{split}.png
"""
import argparse

import matplotlib.pyplot as plt
import torch

from config import VAE
from utils import fig_path, flow_name, load_dataset, load_flow, load_vae

seed = 0                      # for the sampled latent codes and pixels


def plot_rows(rows, n_cols, fname=None):
    """One row per (label, images) pair, one column per image."""
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(1.2 * n_cols, 1.3 * len(rows)), squeeze=False)
    for r, (name, imgs) in enumerate(rows):
        for c in range(n_cols):
            axes[r, c].imshow(imgs[c].view(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=8, family="serif")
    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    if fname is not None:
        plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.show()


def main(family, idxs, split="val"):
    torch.manual_seed(seed)
    enc, dec = load_vae(VAE)
    X = load_dataset("mnist_bin")[split][idxs]        # (len(idxs), 784), in the order of idxs

    with torch.no_grad():
        if family == "ffg":
            mu, logsig = enc(X)
            z = mu + torch.exp(logsig) * torch.randn_like(mu)                 # one code per image from q(z|x)
            rows = [("original", X), ("grey, z = mu", torch.sigmoid(dec(mu)))]
        else:
            z = torch.cat([load_flow(flow_name(idx, VAE, split)).sample(1)[0] for idx in idxs])   # one code per image, each from its own flow
            rows = [("original", X)]

        mean_at_z = torch.sigmoid(dec(z))
        rows += [(f"grey, z ~ q_{family}", mean_at_z),
                 ("sample", torch.bernoulli(mean_at_z))]                       # binary image drawn from p(x|z)

    plot_rows(rows, len(idxs), fig_path(f"recon_{family}_{VAE}_{split}.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="ffg", choices=["ffg", "flow"])
    p.add_argument("--idxs", type=int, nargs="+", default=list(range(30)), help="images shown, one column each")
    p.add_argument("--split", default="val")
    args = p.parse_args()
    main(args.family, args.idxs, args.split)
