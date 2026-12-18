"""Runs the pipeline stage by stage, with the default arguments of every script, and makes the figures.

    python run_all.py                          # every stage (long on CPU, see README.md)
    python run_all.py --stages data vae fig2   # some stages only, in the order of STAGES
    python run_all.py --quick                  # small version of every stage, to check that everything runs
    python run_all.py --stages avi --seeds 0   # encoders with one seed instead of six

Each stage trains what it needs, then makes its figures. A training run whose output file already exists is
skipped (the pipeline can be resumed after an interruption); --force recomputes it.
Outputs go to outputs/ (outputs_quick/ with --quick); figures to outputs/figures/.
The --quick results are not meaningful: few epochs and steps, 3 architectures and 2 seeds.
"""
import argparse
import os
import subprocess
import sys
import time

import config as C
from utils import flow_name, optffg_name

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["data", "vae", "fig2", "morph", "sharedflow", "avi"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
p.add_argument("--quick", action="store_true", help="small version of every stage")
p.add_argument("--force", action="store_true", help="recompute the runs that already exist")
p.add_argument("--out", default=None, help="output folder (default: outputs/ or outputs_quick/)")
p.add_argument("--no_figures", action="store_true", help="train only")
p.add_argument("--seeds", type=int, nargs="+", default=None,
               help="seeds of the encoders of the avi stage (default: SEEDS of config.py, 0 to 5)")
args = p.parse_args()

Q = args.quick
out = os.path.abspath(args.out or os.path.join(HERE, "outputs_quick" if Q else "outputs"))
env = os.environ | {"PGM_OUT": out, "MPLBACKEND": "Agg",      # Agg: figures are saved, no window opens
                    "PYTHONWARNINGS": "ignore:FigureCanvasAgg is non-interactive:UserWarning"}
failed = []


def run(script, *script_args, output=None, figure=False):
    """Runs one script. A training run is skipped if outputs/<output>.pt exists. A failed figure script is
    reported at the end; a failed training script stops the pipeline (the next stages need its output)."""
    if figure and args.no_figures:
        return
    if output is not None and not args.force and os.path.exists(os.path.join(out, f"{output}.pt")):
        print(f"-- skip {script}: {output} exists")
        return
    cmd = [sys.executable, os.path.join(HERE, script), *map(str, script_args)]
    shown = " ".join([script, *map(str, script_args)])
    print(f"\n>> python {shown}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, env=env, cwd=HERE)
    print(f"-- {script}: {time.time() - t0:.0f} s", flush=True)
    if result.returncode != 0:
        if not figure:
            sys.exit(f"{script} failed: stopping")
        failed.append(shown)


# smaller settings for --quick; the arguments that appear in a run name are kept, except the steps of step B
epochs_vae = 2 if Q else 300
steps_fvi = 100 if Q else 3000
steps_morph = ["--steps", 20, "--sample_size", 4] if Q else []
steps_T = 20 if Q else 5000
steps_restarts = 20 if Q else 3000
steps_cont = 5 if Q else 500
epochs_mnist = 1 if Q else 300
epochs_path = 2 if Q else 300
archs = [[300], [100, 100], [100, 100, 100]] if Q else C.ARCHS + C.ARCHS_FFG_ONLY
seeds = args.seeds if args.seeds is not None else ([0, 1] if Q else C.SEEDS)
cont = f"cont_{C.FLOW_T}_steps{steps_cont}_S32_BFGS"            # name of the step-B run (C.CONT without --quick)

print(f"outputs: {out}")

if "data" in args.stages:
    run("MNIST.py", output=C.MNIST)
    run("make_morph.py", output=C.MORPH)

if "vae" in args.stages:
    run("train_vae.py", "--epochs", epochs_vae, output=C.VAE)
    run("reconstruct.py", figure=True)
    run("posterior_map.py", figure=True)

if "fig2" in args.stages:
    for idx in C.FIG2_IDXS:
        run("training_FVI_FFG.py", "--idx", idx, "--steps", steps_fvi, output=optffg_name(idx, C.VAE, C.SPLIT))
        run("training_FVI_Flow.py", "--idx", idx, "--annealing", "--beta0", 0.0, "--steps", steps_fvi,
            output=flow_name(idx, C.VAE, C.SPLIT, annealing=True))
    run("fig2.py", figure=True)

if "morph" in args.stages:
    run("morphing.py", figure=True)
    run("training_FVI_morphing.py", "--family", "ffg", "--n_restarts", 20, *steps_morph, output=C.FFG_PATH)

if "sharedflow" in args.stages:
    run("training_FVI_sharedflowA.py", "--steps_T", steps_T, output=C.FLOW_T)
    run("training_FVI_sharedflow_restarts.py", "--steps", steps_restarts, output=C.FLOW_RESTARTS)
    run("training_FVI_sharedflowB.py", "--steps", steps_cont, output=cont)
    run("KL_analyse.py", "--cont_run", cont, figure=True)
    run("sharedflow_vs_true.py", "--cont_run", cont, figure=True)
    run("sharedflow_plot.py", "--cont_run", cont, figure=True)
    run("shareflow_continuation.py", "--cont_run", cont, figure=True)

if "avi" in args.stages:
    for h in archs:
        for s in seeds:
            init = C.enc_name(C.MNIST, "ffg", h, s)               # encoder trained on MNIST, starting point of the fine-tuning
            run("training_AVI.py", "--data", C.MNIST, "--hidden_dim_enc", *h, "--seed", s, "--epochs", epochs_mnist,
                output=init)
            run("training_AVI.py", "--data", C.MORPH, "--family", "ffg", "--hidden_dim_enc", *h, "--seed", s,
                "--init_from_enc", init, "--epochs", epochs_path, output=C.enc_name(C.MORPH, "ffg", h, s, finetuned=True))
            if h in C.ARCHS:
                run("training_AVI.py", "--data", C.MORPH, "--family", "sharedflow", "--hidden_dim_enc", *h, "--seed", s,
                    "--init_from_enc", init, "--epochs", epochs_path,
                    output=C.enc_name(C.MORPH, "sharedflow", h, s, finetuned=True))
    run("morphing_analysis.py", figure=True)
    run("amortization_vs_kappa.py", "--recompute", figure=True)
    run("plot_gap.py", "--recompute", "--cont_run", cont, figure=True)
    run("encoder_traj.py", "--cont_run", cont, figure=True)

if failed:
    print("\nfigure scripts that failed:\n  " + "\n  ".join(failed))
else:
    print(f"\ndone; figures in {os.path.join(out, 'figures')}")
