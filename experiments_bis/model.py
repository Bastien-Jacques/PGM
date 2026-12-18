"""Networks: encoder, decoder and the 2D RealNVP flow.

VAE of Cremer et al. (2018), Figure 2:
- encoder 784 - 100 - 4: for an image x it outputs the mean and the log standard deviation of a
  diagonal Gaussian q(z|x) in dimension d = 2, hence 2d = 4 outputs;
- decoder 2 - 100 - 784: for a latent z it outputs the 784 logits of the Bernoulli pixels of p(x|z);
- tanh activations, Adam with lr 1e-4, batch size 50 (see train_vae.py).
"""
import math as m

import torch
import torch.nn as nn

activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


def make_mlp(in_dim: int, hidden_dims: list, act: str):
    """Linear layers of sizes hidden_dims, each followed by the activation."""
    layers, d = [], in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(activations[act]())
        d = h
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim_enc, latent_dim, act="tanh"):
        super().__init__()
        self.trunk = make_mlp(input_dim, hidden_dim_enc, act)
        self.mu = nn.Linear(hidden_dim_enc[-1], latent_dim)
        self.logsigma = nn.Linear(hidden_dim_enc[-1], latent_dim)

    def forward(self, x):
        h = self.trunk(x)
        return self.mu(h), self.logsigma(h)          # (B, d), (B, d)


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim_dec, output_dim, act="tanh"):
        super().__init__()
        self.trunk = make_mlp(latent_dim, hidden_dim_dec, act)
        self.logits = nn.Linear(hidden_dim_dec[-1], output_dim)

    def forward(self, z):
        return self.logits(self.trunk(z))            # (B, 784) logits of p(x|z)


# RealNVP coupling layer in 2D:
#   z_1' = z_1,   z_2' = z_2 * exp(s(z_1)) + t(z_1),   with s and t given by a small network
#   log |det dz'/dz| = s(z_1)
# With flip = True the roles of the two coordinates are exchanged.

class RealNVPCoupling(nn.Module):
    def __init__(self, hidden=32, flip=False):
        super().__init__()
        self.flip = flip
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 2))   # one coordinate -> (s, t)
        nn.init.zeros_(self.net[-1].weight)          # s = t = 0 at start: the layer starts as the identity
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        a, b = (z[:, 0:1], z[:, 1:2]) if not self.flip else (z[:, 1:2], z[:, 0:1])
        s, t = self.net(a).chunk(2, dim=-1)          # (S, 1) each
        b_new = b * torch.exp(s) + t
        z_new = torch.cat([a, b_new], dim=-1) if not self.flip else torch.cat([b_new, a], dim=-1)
        return z_new, s.squeeze(-1)                  # new points, log-det (S,)

    def inverse(self, z_new):
        """Inverse of the layer; used to evaluate the density of the flow at given points (plots)."""
        a_new, b_new = (z_new[:, 0:1], z_new[:, 1:2]) if not self.flip else (z_new[:, 1:2], z_new[:, 0:1])
        s, t = self.net(a_new).chunk(2, dim=-1)
        a, b = a_new, (b_new - t) * torch.exp(-s)
        z = torch.cat([a, b], dim=-1) if not self.flip else torch.cat([b, a], dim=-1)
        return z, -s.squeeze(-1)


# Flow: z_0 ~ q_0 = N(mu, diag(sigma^2)), then K coupling layers with alternating flip,
#   z_K = f_K o ... o f_1 (z_0)
# Change of variables: log q(z_K) = log q_0(z_0) - sum_k log |det df_k/dz|.

class Flow2D(nn.Module):
    def __init__(self, n_layers=8, hidden=32, mu_init=None, logsigma_init=None):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(2) if mu_init is None else mu_init.clone())
        self.logsigma = nn.Parameter(torch.zeros(2) if logsigma_init is None else logsigma_init.clone())
        self.layers = nn.ModuleList([RealNVPCoupling(hidden, flip=(k % 2 == 1)) for k in range(n_layers)])

    def log_q0(self, z0):
        """Log density of the Gaussian base at z0 (S, 2)."""
        u = (z0 - self.mu) / torch.exp(self.logsigma)
        return -0.5 * (u ** 2).sum(-1) - self.logsigma.sum() - m.log(2 * m.pi)

    def sample(self, S):
        """S reparameterized samples z_K and their log density log q(z_K)."""
        z = self.mu + torch.exp(self.logsigma) * torch.randn(S, 2, device=self.mu.device)
        log_q = self.log_q0(z)
        for layer in self.layers:
            z, log_det = layer(z)
            log_q = log_q - log_det
        return z, log_q

    def log_prob(self, z):
        """Log density of the flow at given points z (S, 2), through the inverse layers."""
        log_det_sum = torch.zeros(z.shape[0], device=z.device)
        for layer in reversed(self.layers):
            z, log_det = layer.inverse(z)
            log_det_sum += log_det
        return self.log_q0(z) + log_det_sum
