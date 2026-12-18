"""A-VI with a frozen decoder: trains a new encoder on mnist_bin or on a morphing path.

Family "ffg": q(z|x) = N(mu(x), diag sigma(x)^2).
Family "sharedflow": q(z|x) = T # N(mu(x), diag sigma(x)^2), with T the shared flow of
training_FVI_sharedflowA.py, frozen. Only the encoder is trained; the decoder is the one of the reference VAE.
With --init_from_enc, the encoder starts from another encoder of the same architecture (fine-tuning).
Kept weights: best validation loss on MNIST, best training loss on a path (there is no validation set:
we want the best fit on these very images).
Needs: the VAE, the dataset, and for "sharedflow" the run of step A.
Output: outputs/<name>.pt with the name given by config.enc_name.
"""
import argparse

import torch

from config import FLOW_T, FLOW_TAG, MORPH, VAE, enc_name
from model import Encoder
from objectives import elbo, elbo_shared_flow
from utils import Logger, cpu_state, load_dataset, load_encoder, load_flow, load_vae, save_run

device = "cuda" if torch.cuda.is_available() else "cpu"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", type=str, default=MORPH)                            # "mnist_bin" or a morphing path
p.add_argument("--hidden_dim_enc", type=int, nargs="+", default=[100])       # architecture of the new encoder
p.add_argument("--latent_dim", type=int, default=2)
p.add_argument("--act", type=str, default="tanh", choices=["tanh", "relu", "elu"])
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch_size", type=int, default=50)
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--init_from_enc", type=str, default=None)        # name of an encoder run to start from (same architecture)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--family", type=str, default="ffg", choices=["ffg", "sharedflow"])
p.add_argument("--flow_run", type=str, default=FLOW_T)           # run of step A holding the shared flow T
p.add_argument("--flow_tag", type=str, default=FLOW_TAG)         # short name of T, for the run name
p.add_argument("--sample_size", type=int, default=32)            # samples per image for the shared-flow ELBO
p.add_argument("--wandb", action="store_true", help="log the metrics to Weights & Biases")
p.add_argument("--project", type=str, default="PGM")
args = p.parse_args()

run_name = enc_name(args.data, args.family, args.hidden_dim_enc, args.seed,
                    finetuned=args.init_from_enc is not None, flow_tag=args.flow_tag, act=args.act)
config = vars(args) | {"model": "avi_frozen_decoder", "vae": VAE}
torch.manual_seed(args.seed)
logger = Logger(run_name, config, args.wandb, args.project)

# data: MNIST has a validation set, a morphing path does not
data = load_dataset(args.data)
if args.data == "mnist_bin":
    X, X_val = data["train"].to(device), data["val"].to(device)
elif args.data.startswith("morph"):
    X, X_val = data["X"].to(device), None
else:
    raise ValueError(f"unknown dataset {args.data}")
N, input_dim = X.shape

# new encoder, frozen decoder of the reference VAE
enc = Encoder(input_dim, args.hidden_dim_enc, args.latent_dim, args.act).to(device)
if args.init_from_enc is not None:
    enc.load_state_dict(load_encoder(args.init_from_enc).state_dict())

_, dec = load_vae(VAE)
dec = dec.to(device).requires_grad_(False)        # gradients flow through the decoder, not into it

# shared-flow family: the frozen T learned by F-VI on the path
if args.family == "sharedflow":
    layers = load_flow(args.flow_run).layers.to(device).requires_grad_(False)


def neg_elbo(x_batch):
    """Mean negative ELBO over the batch, in the chosen family."""
    if args.family == "ffg":
        return -elbo(x_batch, enc, dec)
    mu, logsig = enc(x_batch)
    return -elbo_shared_flow(x_batch, dec, layers, mu, logsig, args.sample_size).mean()


optimizer = torch.optim.Adam(enc.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=50)
best_loss, best_state = float("inf"), None             # validation loss on MNIST, training loss on a path

for epoch in range(args.epochs):
    train_loss_tot = 0.0
    perm = torch.randperm(N, device=device)
    for i in range(0, N, args.batch_size):
        x_batch = X[perm[i:i + args.batch_size]]
        loss = neg_elbo(x_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss_tot += loss.item() * x_batch.shape[0]
    scheduler.step(train_loss_tot)
    log = {"epoch": epoch, "train_loss": train_loss_tot / N, "lr": optimizer.param_groups[0]["lr"]}

    if X_val is None:
        score = train_loss_tot / N
    else:
        with torch.no_grad():
            score = neg_elbo(X_val).item()
        log["val_loss"] = score
    if score < best_loss:
        best_loss, best_state = score, cpu_state(enc)

    logger.log(log)

save_run(run_name, {"enc": best_state, "input_dim": input_dim, "hidden_dim_enc": args.hidden_dim_enc,
                    "latent_dim": args.latent_dim, "act": args.act, "best_loss": best_loss, "config": config})
logger.finish({"best_validation" if X_val is not None else "best_train_loss": best_loss})
