"""ELBO estimators. The likelihood is Bernoulli on the 784 pixels, the prior is N(0, I) in dimension 2."""
import math as m

import torch
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl_divergence


def elbo(x, enc, dec, family="ffg", reduce=True):
    """ELBO of an encoder (amortized FFG), one sample per image. Used to train a VAE or an encoder."""
    mu, logsigma = enc(x)
    z = mu + torch.exp(logsigma) * torch.randn_like(mu)
    logits = dec(z)
    # log p(x|z) = -BCE(logits, x), summed over the 784 pixels: (B,)
    reconstruction = -F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(-1)

    if family != "ffg":
        raise NotImplementedError(f"family {family} is not implemented")

    q = Independent(Normal(mu, torch.exp(logsigma)), 1)                         # q(z|x), diagonal Gaussian
    prior = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)   # p(z) = N(0, I)
    kl = kl_divergence(q, prior)                                                # (B,), closed form

    elbo = reconstruction - kl
    return elbo.mean() if reduce else elbo


def elbo_ffg_batch(X, dec, mu, logsig, S=64):
    """ELBO of free diagonal Gaussians, one per image (F-VI). X: (B, 784); mu, logsig: (B, 2). Returns (B,)."""
    eps = torch.randn(S, *mu.shape, device=mu.device)                                 # (S, B, 2)
    z = mu + torch.exp(logsig) * eps                                                 # (S, B, 2)
    logits = dec(z.reshape(-1, 2)).reshape(S, mu.shape[0], -1)                        # (S, B, 784)
    log_lik = (X * F.logsigmoid(logits) + (1 - X) * F.logsigmoid(-logits)).sum(-1)   # (S, B)
    kl = (0.5 * (mu ** 2 + torch.exp(2 * logsig) - 1) - logsig).sum(-1)              # (B,), closed form
    return log_lik.mean(0) - kl


def elbo_ffg(x, dec, mu, logsig, S=64):
    """ELBO of a free diagonal Gaussian for a single image x (784,); mu, logsig: (2,)."""
    z = mu + torch.exp(logsig) * torch.randn(S, 2, device=mu.device)                 # (S, 2)
    logits = dec(z)                                                                  # (S, 784)
    log_lik = x @ F.logsigmoid(logits).T + (1 - x) @ F.logsigmoid(-logits).T         # (S,)
    kl = (0.5 * (mu ** 2 + torch.exp(2 * logsig) - 1) - logsig).sum()
    return log_lik.mean() - kl


def elbo_flow_mc(x, dec, flow, S=64, beta=1):
    """ELBO of a flow for a single image x (784,), Monte Carlo with S samples.
    beta < 1 tempers the likelihood (annealing); beta = 1 gives the ELBO."""
    z, log_q = flow.sample(S)                                                        # (S, 2), (S,)
    logits = dec(z)
    log_lik = x @ F.logsigmoid(logits).T + (1 - x) @ F.logsigmoid(-logits).T         # (S,), uses sigma(-y) = 1 - sigma(y)
    log_prior = -0.5 * (z ** 2).sum(-1) - m.log(2 * m.pi)                            # (S,)
    return (beta * log_lik + log_prior - log_q).mean()


def elbo_shared_flow(X, dec, layers, mu, logsig, S=32, beta=1.0, eps=None):
    """ELBO of q_n = T # N(mu_n, sigma_n^2) for each image n, with T the composition of the shared coupling layers.
    X: (R, 784); mu, logsig: (R, 2), one base per image. eps: optional fixed noise (S, 1, 2) shared by the images.
    Returns (R,)."""
    if eps is None:
        eps = torch.randn(S, *mu.shape, device=mu.device)                              # (S, R, 2)
    else:
        eps = eps.expand(-1, *mu.shape)                                                # same draws for every image

    z = (mu + torch.exp(logsig) * eps).reshape(-1, 2)                                  # base samples (S * R, 2)
    log_q = (-0.5 * eps ** 2 - logsig - 0.5 * m.log(2 * m.pi)).sum(-1)                 # base log-density (S, R)
    for layer in layers:                                                               # push the samples through T
        z, log_det = layer(z)
        log_q = log_q - log_det.view(S, -1)
    z = z.view(S, -1, 2)
    logits = dec(z.reshape(-1, 2)).view(S, z.shape[1], -1)                             # (S, R, 784)
    log_lik = (X * F.logsigmoid(logits) + (1 - X) * F.logsigmoid(-logits)).sum(-1)     # (S, R)
    log_prior = -0.5 * (z ** 2).sum(-1) - m.log(2 * m.pi)                              # (S, R)
    kl = log_q - log_prior
    return (beta * log_lik - kl).mean(0)                                               # (R,)
