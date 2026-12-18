# Experiments: amortization and inference gaps in a VAE with a 2D latent space

Code of the experiments of the project on

- Cremer, Li & Duvenaud (2018), *Inference Suboptimality in Variational Autoencoders*;
- Margossian & Blei (2024), *Amortized Variational Inference: When and Why?*

All the experiments use one VAE trained on binarized MNIST with a 2D latent space (the setting of Figure 2 of
Cremer et al.). In 2D, the exact posterior $p(z\mid x)$ and $\log p(x)$ are computed by quadrature on a grid, so
every gap is computed exactly, without IWAE or AIS.

This folder runs on its own: the datasets and the trained models are produced by the scripts and stored on
disk. No account is needed. (The folder `../experiments` holds the authors' working version, which loads its
inputs from a private Weights & Biases project.)

## Installation

```bash
pip install -r requirements.txt        # or, from the root of the repository: uv sync
```

Python 3.9 or later (tested with 3.12) and PyTorch 2. A CPU is enough; a GPU is used if available.

## Quick check

```bash
cd experiments_bis
python run_all.py --quick
```

This runs a reduced version of every stage (few epochs and optimization steps, 3 encoder architectures,
2 seeds) and writes every figure in `outputs_quick/figures/`. It takes about 35 minutes on a laptop CPU, plus
the download of MNIST (12 MB). The numbers and figures it produces are not meaningful; it only checks that
the code runs.

## Full pipeline

```bash
python run_all.py                              # every stage, in order
python run_all.py --stages data vae fig2       # some stages only
```

Each stage trains what it needs, then makes its figures. A run whose output file already exists is skipped,
so the pipeline can be stopped and resumed; `--force` recomputes. Each stage needs the outputs of the stages
above it.

| Stage | What is computed | Figures | CPU time |
|---|---|---|---|
| `data` | binarized MNIST (`MNIST.py`); morphing path between validation images 0 and 1 (`make_morph.py`) | | < 1 min |
| `vae` | reference VAE (`train_vae.py`) | reconstructions, map of exact posteriors | 45 min |
| `fig2` | optimal FFG and optimal flow of 7 validation images (`training_FVI_FFG.py`, `training_FVI_Flow.py`) | Figure 2 of Cremer et al. | 10 min |
| `morph` | optimal FFG of the 1001 images of the path, best of 20 starts (`training_FVI_morphing.py`) | frames and exact posteriors along the path | 20 h |
| `sharedflow` | shared-flow F-VI: step A, 10 random restarts, step B | KL along the path, shared flow versus exact posterior, diagnostics of the sweeps and restarts | 5 h |
| `avi` | encoders trained on MNIST, then fine-tuned on the path in the FFG and shared-flow families, 12 architectures × 6 seeds (`training_AVI.py`) | gap versus stiffness, summary table, encoder trajectories | 60 h |

The CPU times are estimates for a laptop CPU (Intel Core i5, 4 cores), extrapolated from the measured time of
an optimization step or an epoch:

- `morph`: 20 starts × 3000 Adam steps on the 1001 images, 1.2 s per step;
- `sharedflow`: step A 5000 steps (50 min), restarts 10 × 3000 steps (4 h), step B under 30 min;
- `avi`: 72 encoders trained for 300 epochs on MNIST, 6 to 16 s per epoch depending on the architecture
  (56 h), then 138 fine-tunings of 300 epochs on the path (6 h).

A GPU is used automatically and reduces these times. On a CPU, the `avi` stage can be reduced with
`python run_all.py --stages avi --seeds 0` (one seed instead of six, about 10 h), or by editing `ARCHS` in
`config.py`. The analysis scripts use every encoder they find and report how many are missing.

## Scripts

Training (each one has `--help`):

| Script | Computes | Output `outputs/<name>.pt` |
|---|---|---|
| `MNIST.py` | statically binarized MNIST, split 50 000 / 10 000 / 10 000 | `mnist_bin` |
| `make_morph.py` | $x_\alpha = (1-\alpha)\,x_0 + \alpha\,x_N$, $\alpha \in \{0, 1/N, \dots, 1\}$ | `morph_val0_1_N1000` |
| `train_vae.py` | VAE 784-100-4 / 2-100-784, tanh, Adam (lr $10^{-4}$), batch 50, 300 epochs | `vae_ffg_h100_tanh_seed0` |
| `training_FVI_FFG.py` | optimal diagonal Gaussian $q^*_{FFG}$ of one image (decoder frozen) | `optffg_...` |
| `training_FVI_Flow.py` | optimal RealNVP flow of one image (decoder frozen) | `optflow_...` |
| `training_FVI_morphing.py` | optimal FFG of every image of the path, best of K starts | `optffg_morph_..._K20_seed0` |
| `training_FVI_sharedflowA.py` | step A: shared flow $T$ and one base $(\mu_n, \log\sigma_n)$ per image, $q_n = T_\# \mathcal{N}(\mu_n, \sigma_n^2)$ | `optsharedflow_...` |
| `training_FVI_sharedflow_restarts.py` | $T$ frozen, K independent random starts per image | `restarts_...` |
| `training_FVI_sharedflowB.py` | step B: $T$ frozen, warm-started sweeps along the path (forward and backward), L-BFGS | `cont_...` |
| `training_AVI.py` | A-VI: new encoder, decoder frozen, FFG or shared-flow family | `enc_...` |

Figures (written in `outputs/figures/`):

| Script | Figure |
|---|---|
| `fig2.py` | exact posterior and amortized FFG, optimal FFG, optimal flow, with the KL of each (Fig. 2 of Cremer et al.) |
| `reconstruct.py` | images and their reconstructions |
| `posterior_map.py` | exact posteriors of 30 images on one plane |
| `morphing.py` | frames of the path, exact posteriors along it, bimodality of the posterior |
| `morphing_analysis.py` | optimal FFG versus encoder along the path: latent trajectories, amortization gap, $W_2$ between neighbours |
| `KL_analyse.py` | $\mathrm{KL}(q \,\|\, p(z\mid x))$ along the path, optimal FFG versus shared flow |
| `sharedflow_vs_true.py` | shared-flow $q$ versus exact posterior around the mode switch |
| `sharedflow_plot.py` | trajectories and continuity of the sweeps; spread of the restarts and smooth selection |
| `shareflow_continuation.py` | warm-started sweeps versus best random restart |
| `amortization_vs_kappa.py` | mean amortization gap versus encoder stiffness $\hat\kappa$ (FFG) |
| `plot_gap.py` | the same for both families, summary table (console and LaTeX) |
| `encoder_traj.py` | latent trajectories of three encoders and their gap near the mode switch |

Shared modules: `model.py` (encoder, decoder, RealNVP flow), `objectives.py` (ELBO estimators), `grid.py`
(exact posterior and $\log p(x)$ by quadrature), `utils.py` (storage, loading, logging), `config.py` (run names).

## Notation used in the code

- $\nu = (\mu_1, \mu_2, \log\sigma_1, \log\sigma_2)$: parameters of a diagonal Gaussian (or of the base of the shared flow).
- Amortization gap of an image: $\mathcal{L}(q^*) - \mathcal{L}(q_{\text{encoder}})$, with $q^*$ the best F-VI solution of the same family.
- $\mathrm{KL}(q \,\|\, p(z\mid x)) = \log p(x) - \mathcal{L}(q)$, with $\log p(x)$ computed on a grid.
- Stiffness of an encoder on the path: $\hat\kappa = \max_n \|\nu(x_{n+1}) - \nu(x_n)\| / \|x_{n+1} - x_n\|$.

## Storage, run names, logging

- Every run is one file `outputs/<run name>.pt`, written when the run ends. Set the environment variable
  `PGM_OUT` to use another folder (e.g. `/kaggle/working`).
- A run name is built from the arguments of the script. `config.py` lists the names obtained with the default
  arguments, which are the ones used by the analysis scripts. If you train with other values of the arguments
  that appear in a name, pass the new name to the analysis script (`--ffg_run`, `--flow_run`, `--cont_run`, ...).
- Training scripts print their metrics; with `--wandb` they also log them to Weights & Biases
  (`pip install wandb`, then `wandb login`).
