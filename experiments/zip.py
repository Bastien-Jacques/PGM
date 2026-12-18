"""Download the wandb artifacts used by the poster into a local folder and zip it.

Run once, with access to the wandb project:
    python download_artifacts.py                  # artifacts/ and artifacts.zip at the root of the repository
    python download_artifacts.py --mnist          # also binarized MNIST (needed by fig2.py, posterior_map.py, reconstruct.py)

Whoever receives the zip unzips it at the root of the repository; utils.py then reads artifacts/<name>/
instead of wandb, and no wandb account is needed.
"""
import argparse
import json
import os
import shutil

import wandb

ENTITY_PROJECT = "bastienjacques38-university-/PGM"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_name = "morph_val0_1_N1000"
vae = "vae_ffg_h100_tanh_seed0"
archs = [[100], [100, 100], [100, 100, 100], [200, 200, 200], [300, 300, 300], [400, 400, 400], [500, 500, 500],
         [600, 600, 600], [200, 200], [300, 300], [300]]
seeds = range(6)
fig2_idxs = [0, 1, 2, 1056, 394, 221, 291]
dims = lambda h: "-".join(map(str, h))

# name: version used for the poster
specs = {
    vae: "v0",
    data_name: "v0",
    f"optffg_{data_name}_initprior_K20_seed0": "v1",                         # F-VI optimum of the FFG
    f"optsharedflow_{data_name}_L8_h32_K10_seed0": "latest",                 # frozen shared flow T
    f"cont_optsharedflow_{data_name}_L8_h32_K10_seed0_steps300": "latest",   # F-VI with the shared flow
}
for h in archs:
    for s in seeds:
        specs[f"enc_{data_name}_ffg_h{dims(h)}_tanh_ft_dec-{vae}_seed{s}"] = "latest"
        specs[f"enc_{data_name}_sharedflow-K10_h{dims(h)}_tanh_ft_dec-{vae}_seed{s}"] = "latest"
for idx in fig2_idxs:                                                          # per-image optima of fig2.py
    specs[f"optffg_{vae}_val{idx}_seed0"] = "latest"
    specs[f"optflow_L8_h32_anneal0.0_{vae}_val{idx}_seed0"] = "latest"

p = argparse.ArgumentParser()
p.add_argument("--out", default=os.path.join(ROOT, "artifacts"))
p.add_argument("--mnist", action="store_true", help="also download binarized MNIST (large)")
p.add_argument("--no_zip", action="store_true")
args = p.parse_args()
if args.mnist:
    specs["mnist_bin"] = "v0"

api = wandb.Api()
missing = []
for name, version in specs.items():
    target = os.path.join(args.out, name)
    if os.path.exists(target):
        print(f"already there: {name}")
        continue
    try:
        art = api.artifact(f"{ENTITY_PROJECT}/{name}:{version}")
    except Exception as e:                                                     # keep going, report at the end
        missing.append(name)
        print(f"MISSING {name}:{version} ({e})")
        continue
    art.download(root=target)
    with open(os.path.join(target, "metadata.json"), "w") as f:                # read by load_flow when offline
        json.dump(art.metadata, f)
    print(f"downloaded {name}:{version} ({art.version})")

if not args.no_zip:
    shutil.make_archive(args.out, "zip", root_dir=os.path.dirname(args.out), base_dir=os.path.basename(args.out))
    print(f"zip written: {args.out}.zip")
if missing:
    print(f"\n{len(missing)} artifacts not found:", *missing, sep="\n  ")