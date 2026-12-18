import json
import os

import torch
from model import Encoder, Decoder, Flow2D

# local copy of the artifacts (unzipped artifacts.zip); if absent, everything is downloaded from wandb
LOCAL_DIR = os.environ.get("PGM_ARTIFACTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts"))

def load_artifact(name, version='v0'):
    local = os.path.join(LOCAL_DIR, name)
    if os.path.isdir(local):                       # offline: the local copy holds the version used for the poster
        return local
    import wandb
    api = wandb.Api()
    return api.artifact(f"bastienjacques38-university-/PGM/{name}:{version}").download()

def load_encoder(run_name, hidden_dim_enc, latent_dim=2, act="tanh", input_dim=784, version="latest"):
    #Rebuild an encoder trained on its own, with a frozen decoder, and load its weights on CPU
    enc = Encoder(input_dim, hidden_dim_enc, latent_dim, act)
    enc.load_state_dict(torch.load(os.path.join(load_artifact(run_name, version), f"{run_name}_enc.pt"), map_location="cpu"))
    return enc.eval()

def load_vae(run_name, hidden_dim_enc, hidden_dim_dec, latent_dim=2, act="tanh", input_dim=784, version ='v0'):
    #Rebuild encoder and decoder with the given architecture and load trained weights on CPU

    artifact_dir = load_artifact(run_name, version)
    enc = Encoder(input_dim, hidden_dim_enc, latent_dim, act)
    dec = Decoder(latent_dim, hidden_dim_dec, input_dim, act)
    enc.load_state_dict(torch.load(os.path.join(artifact_dir, f"{run_name}_enc_vae.pt"), map_location="cpu"))
    dec.load_state_dict(torch.load(os.path.join(artifact_dir, f"{run_name}_dec_vae.pt"), map_location="cpu"))
    return enc.eval(), dec.eval()

def load_flow(run_name, version = "v0"):
    local = os.path.join(LOCAL_DIR, run_name)
    if os.path.isdir(local):                       # offline: metadata saved by download_artifacts.py
        with open(os.path.join(local, "metadata.json")) as f:
            cfg = json.load(f)
        path = local
    else:
        import wandb
        art = wandb.Api().artifact(f"bastienjacques38-university-/PGM/{run_name}:{version}")
        cfg, path = art.metadata, art.download()
    flow = Flow2D(n_layers=cfg["n_layers"], hidden=cfg["hidden_dim_flow"])
    flow.load_state_dict(torch.load(os.path.join(path, f"{run_name}.pt"), map_location="cpu"))
    return flow.eval()

def load_optimal_ffg(idx, vae_name, split, seed=0):
    # optimal Gaussian of one image, saved by trainingFFG.py as {"mu": ..., "logsig": ...}
    name = f"optffg_{vae_name}_{split}{idx}_seed{seed}"
    saved = torch.load(os.path.join(load_artifact(name, "latest"), f"{name}.pt"))
    return saved["mu"].reshape(-1), saved["logsig"].reshape(-1)     # (2,) each, whatever the saved shape


def flow_name(idx, vae_name, split, n_layers=8, hidden=32, seed=0, annealing = False, beta0 = 0.0):
    if not annealing:
        return f"optflow_L{n_layers}_h{hidden}_{vae_name}_{split}{idx}_seed{seed}"
    else: return f"optflow_L{n_layers}_h{hidden}_anneal{beta0}_{vae_name}_{split}{idx}_seed{seed}"

def load_dataset(name="mnist_bin", version="v0"):
    #Download the dataset artifact and load the tensors it contains
    return torch.load(os.path.join(load_artifact(name, version), f"{name}.pt"))

def load_run(spec, default_version="latest"):
    """Load the file name.pt stored in a wandb artifact; spec is "name" or "name:vK". Tensors are loaded on CPU."""
    name, _, version = spec.partition(":")
    path = os.path.join(load_artifact(name, version or default_version), f"{name}.pt")
    return torch.load(path, map_location="cpu", weights_only=False)