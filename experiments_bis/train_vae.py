"""Reference VAE of Cremer et al. (2018), Figure 2, trained on binarized MNIST.

Encoder 784-100-4, decoder 2-100-784, tanh, Adam with lr 1e-4, batch size 50, 300 epochs, FFG family
(diagonal Gaussian q(z|x)). The weights with the best validation ELBO are kept.
Only the decoder of this VAE is used by the other scripts (frozen), except fig2.py and reconstruct.py which
also show its encoder (amortized FFG).
Needs: mnist_bin (MNIST.py). Output: outputs/vae_{family}_h{hidden}_{act}_seed{seed}.pt
"""
import argparse

import torch

from model import Decoder, Encoder
from objectives import elbo
from utils import Logger, cpu_state, load_dataset, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--hidden_dims", type=int, nargs="+", default=[100])      # same hidden layers for encoder and decoder
p.add_argument("--latent_dim", type=int, default=2)
p.add_argument("--act", type=str, default="tanh", choices=["tanh", "relu", "elu"])
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch_size", type=int, default=50)
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--family", type=str, default="ffg", choices=["ffg"])
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

run_name = f"vae_{args.family}_h{'-'.join(map(str, args.hidden_dims))}_{args.act}_seed{args.seed}"
config = vars(args) | {"model": "vae"}
torch.manual_seed(args.seed)
logger = Logger(run_name, config, args.wandb, args.project)

data = load_dataset("mnist_bin")
X_train, X_val = data["train"].to(device), data["val"].to(device)
N, input_dim = X_train.shape

enc = Encoder(input_dim, args.hidden_dims, args.latent_dim, args.act).to(device)
dec = Decoder(args.latent_dim, args.hidden_dims, input_dim, args.act).to(device)
optimizer = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)

best_val, best = float("inf"), None
for epoch in range(args.epochs):
    train_loss_tot = 0.0
    perm = torch.randperm(N, device=device)                  # new order of the training images at each epoch
    for i in range(0, N, args.batch_size):
        x_batch = X_train[perm[i:i + args.batch_size]]
        loss = -elbo(x_batch, enc, dec)                       # mean negative ELBO on the batch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss_tot += loss.item() * x_batch.shape[0]

    with torch.no_grad():
        val_loss = -elbo(X_val, enc, dec).item()              # mean negative ELBO on the validation set
    if val_loss < best_val:
        best_val, best = val_loss, {"enc": cpu_state(enc), "dec": cpu_state(dec), "epoch": epoch}

    logger.log({"epoch": epoch, "train_loss": train_loss_tot / N, "val_loss": val_loss})

save_run(run_name, best | {"input_dim": input_dim, "hidden_dim_enc": args.hidden_dims,
                           "hidden_dim_dec": args.hidden_dims, "latent_dim": args.latent_dim,
                           "act": args.act, "best_val": best_val, "config": config})
logger.finish({"best_val_neg_elbo": best_val})
