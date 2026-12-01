"""Networks, metrics and gates of the family compress-vae (trusted side; the solver never sees this file).

Source VAE (64 inputs, 128 hidden units, 8 latent coordinates, frozen decoder 8 -> 128 -> 64), float64:
  h  = relu(W x + b)                 W [128,64], b [128]
  mu = M h + a                       M [8,128],  a [8]
  l  = -2 + 4 tanh(L h + d)          L [8,128],  d [8]        log variances, inside (-6, 2)
  q(z | x) = N(mu, diag(exp(l)))
  decoder: g(z) = D2 relu(D1 z + e1) + e2          D1 [128,8], e1 [128], D2 [64,128], e2 [64]
Candidate: W is replaced by the product U V (U [128,r], V [r,64]), evaluated as U (V x) + b; every other array
is the source's.
"""
import math

import numpy as np

N_IN, N_HID, N_LAT = 64, 128, 8
RANK = {1: 32, 2: 24, 3: 16, 4: 8}         # the declared axis: rank of the factorization of W
N_NOISE = 8                               # common latent noise draws per hidden test input
LIMIT = 1e6                               # largest magnitude accepted in a submitted array or an input
NET_KEYS = ("W", "b", "M", "a", "L", "d", "D1", "e1", "D2", "e2")
Z95 = 1.959963984540054                   # two-sided 95% normal quantile

# Gates (frozen 16 November 2026 after calibration on the development networks; see QUALIFICATION.md)
GATE_MEAN_K = 0.05                        # mean of K(x) over the hidden inputs, nats per latent coordinate
GATE_P95_K = 0.15                         # 95th percentile of K(x)
GATE_RECON = 0.02                         # mean reconstruction deterioration / mean source reconstruction loss


def encode(net, x, U=None, V=None):
    """Returns h, mu, l for inputs x [n,64]; with U, V the first layer is U (V x) + b."""
    x = np.asarray(x, dtype=np.float64)
    if U is None:
        z = x @ net["W"].T + net["b"]
    else:
        z = (x @ np.asarray(V, dtype=np.float64).T) @ np.asarray(U, dtype=np.float64).T + net["b"]
    h = np.maximum(z, 0.0)
    mu = h @ net["M"].T + net["a"]
    l = -2.0 + 4.0 * np.tanh(h @ net["L"].T + net["d"])
    return h, mu, l


def decode(net, z):
    z = np.asarray(z, dtype=np.float64)
    return np.maximum(z @ net["D1"].T + net["e1"], 0.0) @ net["D2"].T + net["e2"]


def kl_parts(mu_t, l_t, mu_s, l_s):
    """Per input and latent coordinate: the mean part and the variance part of KL(q_T || q_S)."""
    mean_part = 0.5 * (mu_s - mu_t) ** 2 * np.exp(-l_s)
    var_part = 0.5 * (np.exp(l_t - l_s) - 1.0 + l_s - l_t)
    return mean_part, var_part


def K_of(mu_t, l_t, mu_s, l_s):
    """K(x) = (1/8) KL(q_T(z|x) || q_S(z|x)), one value per input."""
    m, v = kl_parts(mu_t, l_t, mu_s, l_s)
    return (m + v).sum(axis=1) / N_LAT


def recon_loss(net, X, mu, l, eps):
    """Per input: mean over the noise draws j of ||x - g(mu + exp(l/2) * eps_j)||^2. eps [n, N_NOISE, 8]."""
    n, R, _ = eps.shape
    z = mu[:, None, :] + np.exp(0.5 * l)[:, None, :] * eps
    out = decode(net, z.reshape(n * R, N_LAT)).reshape(n, R, N_IN)
    return ((np.asarray(X, dtype=np.float64)[:, None, :] - out) ** 2).sum(axis=2).mean(axis=1)


def mean_interval(v):
    v = np.asarray(v, dtype=np.float64)
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v)))
    return m, [m - Z95 * se, m + Z95 * se]


def binom_cdf(n, p):
    """[P(Bin(n, p) <= k) for k = 0..n], from log terms (no scipy in the runtime)."""
    logs = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
                     for i in range(n + 1)])
    pmf = np.exp(logs - logs.max())
    return np.cumsum(pmf / pmf.sum())


def quantile_ranks(n, q=0.95):
    """Ranks (1..n) of the order statistics that bound the distribution-free 95% interval of the q-quantile:
    lo is the largest rank with P(Bin(n,q) <= lo - 1) <= 0.025, hi the smallest rank with P(Bin(n,q) <= hi - 1) >= 0.975."""
    F = binom_cdf(n, q)
    lo = max([k for k in range(1, n + 1) if F[k - 1] <= 0.025] or [1])
    hi = min([k for k in range(1, n + 1) if F[k - 1] >= 0.975] or [n])
    return lo, hi


def quantile_interval(v, q=0.95):
    """Point estimate (linear interpolation) and the order-statistic 95% interval [x_(lo), x_(hi)] of the q-quantile."""
    s = np.sort(np.asarray(v, dtype=np.float64))
    lo, hi = quantile_ranks(len(s), q)
    return float(np.quantile(s, q)), [float(s[lo - 1]), float(s[hi - 1])]
