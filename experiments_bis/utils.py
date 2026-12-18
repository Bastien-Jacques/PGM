"""Storage of the runs on disk, loading of trained models, and optional logging to Weights & Biases.

Every script saves its result as a single file OUT_DIR/<run name>.pt, written once the run is finished.
A script that needs the result of another one loads it with load_run(<run name>).
OUT_DIR is experiments_bis/outputs by default; set the environment variable PGM_OUT to use another folder.
Figures are written in OUT_DIR/figures.
"""
import os

import torch

from model import Decoder, Encoder, Flow2D

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("PGM_OUT", os.path.join(ROOT, "outputs"))
FIG_DIR = os.path.join(OUT_DIR, "figures")
DATA_DIR = os.path.join(ROOT, "data")                  # raw MNIST download (torchvision)


# ---------------------------------------------------------------- files

def run_path(name):
    return os.path.join(OUT_DIR, f"{name}.pt")


def run_exists(name):
    return os.path.exists(run_path(name))


def save_run(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(obj, run_path(name))
    print(f"saved {run_path(name)}")


def load_run(name):
    """Load the file of a run, on CPU. A version suffix ':vK' (wandb convention) is ignored."""
    name = name.partition(":")[0]
    path = run_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the script that produces '{name}' first "
                                f"(see README.md, or run_all.py).")
    return torch.load(path, map_location="cpu", weights_only=False)


def fig_path(filename):
    os.makedirs(FIG_DIR, exist_ok=True)
    return os.path.join(FIG_DIR, filename)


def cpu_state(module):
    """Copy of the weights of a module on CPU, to keep the best weights during training."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# ---------------------------------------------------------------- models and data

def load_dataset(name="mnist_bin"):
    """mnist_bin: {"train", "val", "test"}; a morphing path: {"alpha", "X", ...}."""
    return load_run(name)


def load_vae(name):
    """Encoder and decoder of a VAE saved by train_vae.py, in eval mode, on CPU."""
    r = load_run(name)
    enc = Encoder(r["input_dim"], r["hidden_dim_enc"], r["latent_dim"], r["act"])
    dec = Decoder(r["latent_dim"], r["hidden_dim_dec"], r["input_dim"], r["act"])
    enc.load_state_dict(r["enc"])
    dec.load_state_dict(r["dec"])
    return enc.eval(), dec.eval()


def load_encoder(name):
    """Encoder saved by training_AVI.py (trained with a frozen decoder), in eval mode, on CPU."""
    r = load_run(name)
    enc = Encoder(r["input_dim"], r["hidden_dim_enc"], r["latent_dim"], r["act"])
    enc.load_state_dict(r["enc"])
    return enc.eval()


def load_flow(name):
    """Flow saved by training_FVI_Flow.py, or shared flow T saved by training_FVI_sharedflowA.py."""
    r = load_run(name)
    flow = Flow2D(n_layers=r["n_layers"], hidden=r["hidden"])
    flow.load_state_dict(r["flow_state"])
    return flow.eval()


def optffg_name(idx, vae_name, split, seed=0):
    """Name of a run of training_FVI_FFG.py (optimal FFG of one image)."""
    return f"optffg_{vae_name}_{split}{idx}_seed{seed}"


def load_optimal_ffg(idx, vae_name, split, seed=0):
    """Optimal Gaussian of one image, saved by training_FVI_FFG.py: mu, logsig of shape (2,)."""
    saved = load_run(optffg_name(idx, vae_name, split, seed))
    return saved["mu"].reshape(-1), saved["logsig"].reshape(-1)


def flow_name(idx, vae_name, split, n_layers=8, hidden=32, seed=0, annealing=False, beta0=0.0):
    """Name of a run of training_FVI_Flow.py (optimal flow of one image)."""
    if not annealing:
        return f"optflow_L{n_layers}_h{hidden}_{vae_name}_{split}{idx}_seed{seed}"
    return f"optflow_L{n_layers}_h{hidden}_anneal{beta0}_{vae_name}_{split}{idx}_seed{seed}"


# ---------------------------------------------------------------- logging

class Logger:
    """Prints the metrics every `print_every` calls of log(). If use_wandb, also sends every call to wandb
    (needs `pip install wandb` and `wandb login`)."""

    def __init__(self, name, config, use_wandb=False, project="PGM", print_every=10):
        self.name, self.print_every, self.n_calls = name, print_every, 0
        self.run = None
        if use_wandb:
            import wandb
            self.run = wandb.init(project=project, name=name, config=config)
        print(f"[{name}] start")

    def log(self, metrics, step=None):
        if self.run is not None:
            self.run.log(metrics, step=step)
        if self.n_calls % self.print_every == 0:
            text = ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in metrics.items())
            print(f"[{self.name}] {text}", flush=True)
        self.n_calls += 1

    def finish(self, summary=None):
        if summary:
            print(f"[{self.name}] " + ", ".join(f"{k} = {v:.4g}" for k, v in summary.items()))
            if self.run is not None:
                self.run.summary.update(summary)
        if self.run is not None:
            self.run.finish()
