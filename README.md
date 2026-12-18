# Does your encoder need glasses ? Amortization, Approximation and Accomodation gaps in Variational Autoencoders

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
$\mathcal Q = \{q_\nu\}$, the ELBO of an observation $x$ is

$$\mathcal L(x, q) = \mathbb E_{q(z\mid x)}\big[\log p_\theta(x, z) - \log q(z\mid x)\big] = \log p_\theta(x) - \mathrm{KL}\big(q(z\mid x)\,\|\,p_\theta(z\mid x)\big).$$

- **F-VI** optimizes $\nu$ separately for each observation: $\nu^\star(x) = \arg\max_\nu \mathcal L(x, q_\nu)$.
- **A-VI** trains a single encoder $x \mapsto \nu_\phi(x)$ for all data.

Cremer et al. [1] split the inference gap into an **approximation gap** (the limit of the family
$\mathcal Q$) and an **amortization gap** (the cost of the encoder):

$$\mathcal G_{am}(x) = \mathcal L(x, q_{\nu^\star(x)}) - \mathcal L(x, q_{\nu_\phi(x)}) \ \ge 0.$$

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
  
  - **Shared flow**: $q_\nu = T_\#\,\mathcal N(\mu, \mathrm{diag}\,\sigma^2)$, with $T$ a RealNVP
    (8 affine coupling layers) learned by F-VI on the path and then **frozen**. Since $T$ is frozen
    and does not depend on $x$, the encoder has exactly the same trainable parameters in both
    families.
- **Encoders.** 11 architectures (1 to 3 hidden layers, widths 100 to 600), 6 seeds each, i.e.
  66 encoders per family. All start from the same MNIST-pretrained weights and are fine-tuned on
  the path.
- **Reference.** $\mathcal L^\star(x)$ is the best ELBO found for $x$, over the F-VI solutions and
  all encoders of the family. Gaps are in nats.

### Result 1: FFG, the optimal map jumps

An FFG is unimodal, so $\nu^\star$ **jumps** at $\alpha_c$ from one mode to the other. A Lipschitz
encoder has to cross a **corridor** between the two, where it fits neither mode: the local gap
reaches about **120 nats**.

Let $\kappa$ be the Lipschitz constant of the encoder, $D = \|\nu^\star_{k+1} - \nu^\star_k\|_2$
the size of the jump and $\ell = \|x_N - x_0\|_2$ the length of the path.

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

| Family | Largest local gap | Path-averaged gap $\bar{\mathcal G}_{am}$ | Dependence on $\hat\kappa$ |
|---|---|---|---|
| FFG | about 120 nats | 0.8 to 3.0 nats | follows $1/\hat\kappa$ |
| Shared flow | below 9 nats | 0.3 to 0.4 nats | none |

**Take-away.** With the same encoders and the same trainable parameters, the flow reduces the
amortization gap by **regularizing the target map**, not by adding encoder capacity. This is an
alternative to the explanation of Cremer et al. [1].

### Limits

A single path, a 2D latent space, and a decoder trained with an FFG encoder and then frozen. The
conjecture is supported empirically but not proved in this setting.

## 4. Setup

The code is in [`experiments_bis/`](experiments_bis/). It runs on CPU and needs no account
(logging to Weights & Biases is optional, with `--wandb`).

```bash
git clone https://github.com/Bastien-Jacques/PGM.git
cd PGM/experiments_bis
pip install -r requirements.txt
```

**Quick check** (about 35 min on CPU, plus the MNIST download): runs every step with few
iterations, to check that the pipeline works. The numbers are not meaningful.

```bash
python run_all.py --quick
```

**Full pipeline**, one stage at a time (CPU times measured on a laptop):

| Stage | Command | What it produces | Time |
|---|---|---|---|
| data | `python run_all.py --stages data` | binarized MNIST, morphing path | < 1 min |
| vae | `python run_all.py --stages vae` | the VAE with a 2D latent space | 45 min |
| fig2 | `python run_all.py --stages fig2` | Figure 2 of Cremer et al. | 10 min |
| morph | `python run_all.py --stages morph` | F-VI with an FFG on the path | 20 h |
| sharedflow | `python run_all.py --stages sharedflow` | the shared flow $T$ and its F-VI solutions | 5 h |
| avi | `python run_all.py --stages avi` | the encoders, gap vs $\hat\kappa$, FFG vs flow | 60 h (10 h with `--seeds 0`) |

Results are saved in `experiments_bis/outputs/` (runs as `.pt` files, figures in
`outputs/figures/`). A run that already exists is not recomputed. Each script can also be run
alone; see [`experiments_bis/README.md`](experiments_bis/README.md) for the list of scripts and
their options.

## References

- [1] C. Cremer, X. Li, D. Duvenaud. *Inference Suboptimality in Variational Autoencoders.* ICML, 2018.
- [2] C. C. Margossian, D. M. Blei. *Amortized Variational Inference: When and Why?* UAI, 2024.
- [3] D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR, 2014.
- [4] L. Dinh, J. Sohl-Dickstein, S. Bengio. *Density Estimation using Real NVP.* ICLR, 2017.
