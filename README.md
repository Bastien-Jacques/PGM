# Does your encoder need glasses? Amortization, Approximation and Accommodation gaps in Variational Autoencoders
 
*Project for Introduction to Probabilistic Graphical Models and Deep Generative Models. Course from MVA master*
*By Bastien Jacques and Nathan Ugwonali.*
 
> **Summary.** The amortization gap of a VAE is driven by the regularity of the map
> $x \mapsto \nu^\star(x)$ from an observation to its optimal variational parameters. When this map
> jumps, a Lipschitz encoder pays a gap that decreases only as $1/\kappa$ with its stiffness
> $\kappa$. A frozen shared normalizing flow makes the map continuous and removes most of the gap,
> with exactly the same trainable encoder parameters.
 
---
 
## 1. Background
 
For a decoder $p_\theta(x \mid z)$ with prior $p(z) = \mathcal N(0, I)$ and a variational family
$\mathcal Q = \lbrace q_\nu \rbrace$, the ELBO of an observation $x$ is
 
$$\mathcal L(x, q) = \mathbb E_{q(z\mid x)}\big[\log p_\theta(x, z) - \log q(z\mid x)\big] = \log p_\theta(x) - \mathrm{KL}\big(q(z\mid x)\,\Vert\,p_\theta(z\mid x)\big).$$
 
- **F-VI** optimizes $\nu$ separately for each observation: $\nu^\star(x) = \arg\max_\nu \mathcal L(x, q_\nu)$.
- **A-VI** trains a single encoder $x \mapsto \nu_\phi(x)$ for all data.
 
Cremer et al. [1] split the inference gap into an **approximation gap** (the limit of the family
$\mathcal Q$) and an **amortization gap** (the cost of the encoder):
 
$$\mathcal G_{am}(x) = \mathcal L(x, q_{\nu^\star(x)}) - \mathcal L(x, q_{\nu_\phi(x)}) \ \ge 0.$$
 
With a 2D latent space, $\log p_\theta(x)$ and the exact posterior are computed by quadrature on a
grid, so every gap is exact (no IWAE or AIS estimate).
 
![Reconstructions of the VAE](figures_local/recon_ffg_vae_ffg_h100_tanh_seed0_val.png)
*Validation images and their reconstructions by the reference VAE with a 2D latent space.*
 
![Figure 2 of Cremer et al. reproduced](figures_local/fig2_vae_ffg_h100_tanh_seed0_val.png)
*Exact posterior (green) and its approximations (blue) on 7 validation images: amortized FFG,
optimal FFG and optimal flow. The first images have simple posteriors, the last ones are bimodal
or banana-shaped.*
 
## 2. The question
 
- Cremer et al. [1] show that the amortization gap often dominates, and that normalizing flows
  reduce it. They attribute this to the flow's extra parameters.
- Margossian & Blei [2] show that, for a broad class of hierarchical models including VAEs, an
  encoder can reach the F-VI solution with a number of parameters that does not grow with the
  number of data points $N$.
 
The difficulty of amortization is therefore not the size of the dataset. We argue that it is the
**regularity of the map** $x \mapsto \nu^\star(x)$ that the encoder has to fit: an encoder is a
Lipschitz function, and it cannot follow a discontinuous target.
 
## 3. What we did (the poster)
 
### Protocol
 
- **Model.** A VAE with a 2D latent space trained on binarized MNIST (one hidden layer of size
  100, tanh). Its decoder is then **frozen**.
- **Morphing path.** $x_\alpha = (1-\alpha)\,x_0 + \alpha\,x_N$ between a 3 ($x_0$) and a 2 ($x_N$),
  with $N+1 = 1001$ images. Along the path the true posterior becomes bimodal, and its mass switches
  from the mode of the 3 to the mode of the 2 at $\alpha_c \approx 0.33$.
- **Two variational families, same encoders.**
  - **FFG**: $q_\nu = \mathcal N(\mu, \mathrm{diag}\,\sigma^2)$, $\nu = (\mu, \log\sigma)$.
  - **Shared flow**: $q_\nu = T_\sharp\,\mathcal N(\mu, \mathrm{diag}\,\sigma^2)$, with $T$ a RealNVP
    (8 affine coupling layers) learned by F-VI on the path and then **frozen**. Since $T$ is frozen
    and does not depend on $x$, the encoder has exactly the same trainable parameters in both
    families.
- **Encoders.** 11 architectures (1 to 3 hidden layers, widths 100 to 600), 6 seeds each, i.e.
  66 encoders per family. All start from the same MNIST-pretrained weights and are fine-tuned on
  the path.
- **Reference.** $\mathcal L^\star(x)$ is the best ELBO found for $x$, over the F-VI solutions and
  all encoders of the family. Gaps are in nats.
 
![Morphing path and exact posteriors](figures_local/morph_posteriors_0_1.png)
*Images of the path (top) and their exact posteriors (bottom). The mass moves from the mode of
the 3 to the mode of the 2.*
 
### Result 1: FFG, the optimal map jumps
 
An FFG is unimodal, so $\nu^\star$ **jumps** at $\alpha_c$ from one mode to the other. A Lipschitz
encoder has to cross a **corridor** between the two, where it fits neither mode: the local gap
reaches about **120 nats**.
 
Figures (PDF): [FFG encoders in the latent space](figures_local/encoder_latent.pdf), where the
means of three FFG encoders cross the corridor against the F-VI optimum, which jumps; and
[their amortization gap along the path](figures_local/encoder_gap.pdf), with a peak at $\alpha_c$
that is narrower for stiffer encoders.
 
Let $\kappa$ be the Lipschitz constant of the encoder, $D = \Vert\nu^\star_{k+1} - \nu^\star_k\Vert_2$
the size of the jump and $\ell = \Vert x_N - x_0\Vert_2$ the length of the path.
 
- **Proposition (necessary condition).** If $\kappa < \kappa^\star = DN/\ell$, then the path-averaged
  gap $\bar{\mathcal G}_{am} > 0$. *Proof:* a zero gap forces $f(x_n) = \nu^\star_n$ for every $n$,
  hence $D \le \kappa\,\ell/N$.
- **Conjecture (lower bound).** Below $\kappa^\star$, there exists $c > 0$ independent of the encoder
  such that $\bar{\mathcal G}_{am} \ge c\,D/(\kappa\ell)$.
 
Empirically, with $\hat\kappa$ the largest slope of the encoder between consecutive images, the
66 FFG encoders follow $c\,D/(\hat\kappa\ell)$ with $c \approx 46$. **The gap depends on the
stiffness of the encoder, not on its architecture**: a large encoder that ends up less stiff can
do worse than a smaller one.
 
### Result 2: a shared flow makes the map continuous
 
A flow can put mass on both modes, joined by a bridge of small mass. The F-VI parameters no
longer jump, and the encoder no longer has to cross a corridor.
 
![Shared-flow encoders in the base space](figures_local/encoder_flow_latent.png)
*Same encoders with the shared flow, in the base space $(\mu_1, \mu_2)$: the F-VI optimum is
continuous.*
 
![Amortization gap of the shared-flow encoders](figures_local/encoder_flow_gap.png)
*Amortization gap along the path with the shared flow: no peak at $\alpha_c$.*
 
![Gap versus stiffness](figures_local/gap_ffg_vs_flow_kappa.png)
*Path-averaged gap against $\hat\kappa$ for the 66 encoders of each family. FFG: the gap follows
$c\,D/(\hat\kappa\ell)$. Shared flow: the gap is small and does not depend on $\hat\kappa$.*
 
| Family | Largest local gap | Path-averaged gap $\bar{\mathcal G}_{am}$ | Dependence on $\hat\kappa$ |
|---|---|---|---|
| FFG | about 120 nats | 0.8 to 3.0 nats | follows $1/\hat\kappa$ |
| Shared flow | below 9 nats | 0.3 to 0.4 nats | none |
 
The full table, by family and number of hidden layers, is [Table 1 of the poster](figures_local/table_PGM.pdf).
 
**Take-away.** With the same encoders and the same trainable parameters, the flow reduces the
amortization gap by **regularizing the target map**, not by adding encoder capacity. This is an
alternative to the explanation of Cremer et al. [1].
 
### Limits
 
A single path, a 2D latent space, and a decoder trained with an FFG encoder and then frozen. The
conjecture is supported empirically but not proved in this setting.
 
## 4. Setup
 
```bash
git clone https://github.com/Bastien-Jacques/PGM.git
cd PGM
uv sync                      # or: pip install torch torchvision numpy matplotlib wandb
```
 
Python 3.12 (pinned in `.python-version`). A CPU is enough to reproduce the figures; the training
scripts use a GPU if one is available.
 
**All scripts are run from the `experiments/` folder** (they import each other), and save their
figures and files in the current folder:
 
```bash
cd experiments
```
 
## 5. Getting the trained models (artifacts)
 
Every trained object (VAE, morphing path, F-VI solutions, shared flow $T$, the 132 encoders) is an
**artifact**, i.e. a folder named after its run. They are provided as a single zip, so that the
figures can be reproduced **without retraining and without a Weights & Biases account**.
 
1. Download `artifacts.zip` from the [release v1.0](https://github.com/Bastien-Jacques/PGM/releases/tag/v1.0).
2. Unzip it **at the root of the repository**, so that you get `PGM/artifacts/<run name>/`.
 
`experiments/utils.py` then reads every artifact from `artifacts/` instead of wandb. To keep the
artifacts elsewhere, set the environment variable `PGM_ARTIFACTS` to their folder.
 
**Binarized MNIST** is needed by `fig2.py`, `plot_morphing.py`, `reconstruct.py` and
`make_morphing.py`. If `artifacts/mnist_bin/` is not in the zip, build it (deterministic, seed 0):
 
```bash
python MNIST.py                        # downloads MNIST and writes mnist_bin.pt
mkdir ../artifacts/mnist_bin
mv mnist_bin.pt ../artifacts/mnist_bin/    # on Windows: move mnist_bin.pt ..\artifacts\mnist_bin\
```
 
The **training scripts** log their results to wandb, so they need a wandb account
(`wandb login`). Retraining everything takes several tens of GPU hours; it is not needed to check
the results.
 
## 6. The scripts
 
All the code is in `experiments/`.
 
### Shared modules (imported by the other scripts)
 
| File | Content |
|---|---|
| `model.py` | The networks: `Encoder` (MLP that outputs $\mu$ and $\log\sigma$), `Decoder` (MLP, Bernoulli logits), and `Flow2D`, a RealNVP of affine coupling layers in 2D (used both for the per-image flows and for the shared flow $T$). |
| `objectives.py` | The ELBOs: `elbo` (VAE training with an FFG encoder), `elbo_ffg` and `elbo_ffg_batch` (free Gaussian parameters, one image or a batch), `elbo_flow_mc` (one flow per image), and `elbo_shared_flow` (shared flow $T$ applied to a per-image Gaussian base, with an optional likelihood tempering $\beta$). |
| `grid.py` | Exact computations in the 2D latent space by quadrature on a grid: `make_grid`, `make_box_grid`, `log_joint_grid`, `log_px` ($\log p_\theta(x)$) and `posterior_on_grid` (exact posterior). |
| `utils.py` | Loading of artifacts: `load_vae`, `load_encoder`, `load_flow`, `load_dataset`, `load_run`. Each one reads `artifacts/<name>/` if it exists, and downloads from wandb otherwise. |
 
### Data
 
| Script | What it does | Output |
|---|---|---|
| `MNIST.py` | Downloads MNIST, binarizes every pixel with a Bernoulli draw (seed 0), and splits it into 50 000 training, 10 000 validation and 10 000 test images. | `mnist_bin.pt` |
| `make_morphing.py` | Builds the morphing path $x_\alpha = (1-\alpha)x_0 + \alpha x_N$ between two images of a split, with $N+1$ images. Defaults: validation images 0 (a 3) and 1 (a 2), $N = 1000$. | artifact `morph_val0_1_N1000` |
 
```bash
python make_morphing.py --split val --i0 0 --iN 1 --N 1000
```
 
### Training
 
The reference VAE (`vae_ffg_h100_tanh_seed0`: encoder 784-100-4, decoder 2-100-784, tanh, as in
Figure 2 of Cremer et al.) is provided in the artifacts.
 
**`training_FVI.py`: factorized variational inference (F-VI).** One run optimizes the variational
parameters of a set of images, with the decoder frozen. The images are the morphing path
(`--data morph_val0_1_N1000`, default) or chosen MNIST images (`--data mnist_bin --split val --idxs ...`).
 
| Mode | What it computes | Output |
|---|---|---|
| `--family ffg` | Optimal FFG of every image: all images optimized together with Adam, $K = 20$ random starts per image (`--n_restarts`), best start kept. | `optffg_<data>_initprior_K20_seed0` |
| `--family sharedflow --step A` | Learns the shared flow $T$: $T$ and one Gaussian base $\nu_n$ per image are optimized together, with a likelihood tempering $\beta$ that goes from 0.01 to 1 over the first half of the training. Only $T$ is kept for what follows. | `optsharedflow_<data>_...` |
| `--family sharedflow --step B` | F-VI with $T$ frozen, by continuation along the path: $\nu_n$ starts from $\nu_{n-1}$, in a forward and a backward sweep (300 Adam steps per image). The F-VI reference of the shared flow. | `cont_<flow_run>_steps300` |
| `--family flow --annealing` | One flow per image, each optimized on its own (Figure 2 of Cremer et al.). Expensive: use it on a few images with `--idxs`. | `optflow_<data>_...` |
 
```bash
python training_FVI.py --family ffg --data morph_val0_1_N1000
python training_FVI.py --family sharedflow --step A --data morph_val0_1_N1000
python training_FVI.py --family sharedflow --step B --data morph_val0_1_N1000 --flow_run optsharedflow_morph_val0_1_N1000_L8_h32_K10_seed0
```
 
**`training_AVI.py`: amortized inference (A-VI).** Trains an encoder with the decoder frozen, in
the FFG family or in the shared-flow family (with $T$ frozen). On MNIST it keeps the encoder with
the best validation loss; on the morphing path, the one with the best training loss. For the poster,
each encoder is first trained on MNIST, then fine-tuned on the path from these weights
(`--init_from_enc`), in both families. Example for the architecture 100-100 and seed 0:
 
```bash
# pretraining on MNIST
python training_AVI.py --data mnist_bin --family ffg --hidden_dim_enc 100 100 --seed 0
# fine-tuning on the path, FFG family
python training_AVI.py --data morph_val0_1_N1000 --family ffg --hidden_dim_enc 100 100 --seed 0 \
    --init_from_enc enc_mnist_bin_ffg_h100-100_tanh_dec-vae_ffg_h100_tanh_seed0_seed0
# fine-tuning on the path, shared-flow family, from the same pretrained weights
python training_AVI.py --data morph_val0_1_N1000 --family sharedflow --hidden_dim_enc 100 100 --seed 0 \
    --flow_run optsharedflow_morph_val0_1_N1000_L8_h32_K10_seed0 --flow_tag K10 \
    --init_from_enc enc_mnist_bin_ffg_h100-100_tanh_dec-vae_ffg_h100_tanh_seed0_seed0
```
 
The poster uses 11 architectures (`--hidden_dim_enc`: 100; 300; 100 100; 200 200; 300 300;
100 100 100; 200 200 200; ...; 600 600 600) and seeds 0 to 5.
 
### Figures and analysis
 
These scripts only read artifacts: with `artifacts/` in place, they run on CPU in a few minutes.
 
| Script | What it does | Figures |
|---|---|---|
| `plot_morphing.py` | Rebuilds the morphing path, computes the exact posterior of its images, and measures their bimodality (height of the second peak over the first) to locate $\alpha_c$. | `morph_posteriors_0_1`, `morph_bimodality_0_1`, one SVG per posterior in `posteriors_svg/` |
| `conjecture.py` | Main evaluation. For each family, computes the ELBO of the 66 encoders and of the F-VI solutions on every image, the best-known reference $\mathcal L^\star$, the gaps, $\hat\kappa$, $D$ and $\kappa^\star$. Results are cached in `gap_ffg_vs_flow.pt` (computed once). | `gap_ffg_vs_flow_kappa` (gap against $\hat\kappa$, both families) and, with `table()`, the LaTeX table `table_gap.tex` (Table 1 of the poster) |
| `encoder_traj.py` | Trajectories of three encoders in the latent space (FFG) or in the base space (shared flow), against the F-VI optimum and the exact posteriors, and their gap along the path. Needs `gap_ffg_vs_flow.pt` from `conjecture.py` (path set by `cache` at the top of the file). | `encoder_latent`, `encoder_gap` (`plot_ffg()`), `encoder_flow_latent`, `encoder_flow_gap` (`plot_flow()`) |
| `fig2.py` | Reproduces Figure 2 of Cremer et al.: exact posterior, amortized FFG, optimal FFG and optimal flow on 7 validation images, with the KL of each approximation. | `fig2_vae_ffg_h100_tanh_seed0_val.pdf` |
| `reconstruct.py` | Original images against their reconstructions by the VAE. | reconstruction grid |
 
```bash
python plot_morphing.py
python conjecture.py                                      # gap vs stiffness (first run: a few minutes)
python -c "import conjecture; conjecture.table()"         # Table 1, in table_gap.tex
python -c "import encoder_traj; encoder_traj.plot_ffg()"  # FFG trajectories and gap
python encoder_traj.py                                    # shared-flow trajectories and gap
python fig2.py
python reconstruct.py
```
 
### Which script makes which figure of the poster
 
| Poster | Script |
|---|---|
| Figure (m), morphing path | `plot_morphing.py` |
| Figures (a) and (b), FFG trajectories and gap | `encoder_traj.py`, `plot_ffg()` |
| Figure (c) and (g), gap against $\hat\kappa$ | `conjecture.py` |
| Figures (e) and (f), shared-flow trajectories and gap | `encoder_traj.py`, `plot_flow()` |
| Table 1 | `conjecture.py`, `table()` |
 
## References
 
- [1] C. Cremer, X. Li, D. Duvenaud. *Inference Suboptimality in Variational Autoencoders.* ICML, 2018.
- [2] C. C. Margossian, D. M. Blei. *Amortized Variational Inference: When and Why?* UAI, 2024.
- [3] D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR, 2014.
- [4] L. Dinh, J. Sohl-Dickstein, S. Bengio. *Density Estimation using Real NVP.* ICLR, 2017.
 
