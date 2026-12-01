"""Exact moments of relu units fed by a Gaussian law (trusted side; used by the generator and the baselines).

For a pair of jointly Gaussian pre-activations A = sa (U + ha), B = sb (V + hb) with U, V standard normal of
correlation rho, Price's theorem gives d Cov(relu A, relu B) / d rho = sa sb P(A > 0, B > 0) = sa sb Phi2(ha, hb; rho)
and Plackett's identity gives d Phi2 / d rho = phi2(ha, hb; rho). Integrating twice from rho = 0, where the two
units are independent, and substituting t = sin(theta):

  Cov(relu A, relu B) = sa sb [ rho Phi(ha) Phi(hb)
        + integral_0^asin(rho) (rho - sin th) exp(-(ha^2 - 2 ha hb sin th + hb^2) / (2 cos^2 th)) / (2 pi) d th ].

The integrand is analytic on the closed interval when |rho| < 1, so Gauss-Legendre quadrature converges
geometrically. Perfectly correlated pairs (rho = +-1: two units that read the same single input) and the
diagonal use closed forms.
"""
import numpy as np
from scipy.special import ndtr

NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)


def phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def relu_mean(h, s):
    """E relu(s (U + h))."""
    return s * (h * ndtr(h) + phi(h))


def relu_var(h, s):
    """Var relu(s (U + h))."""
    m1 = h * ndtr(h) + phi(h)
    return s * s * ((h * h + 1.0) * ndtr(h) + h * phi(h) - m1 * m1)


def _at_plus_one(ha, hb):
    """Cov(relu(U + ha), relu(U + hb)): the two units are driven by the same variable."""
    c = np.minimum(ha, hb)
    return ndtr(c) - c * phi(c) + (ha + hb) * phi(c) + ha * hb * ndtr(c) - relu_mean(ha, 1.0) * relu_mean(hb, 1.0)


def _at_minus_one(ha, hb):
    """Cov(relu(U + ha), relu(-U + hb))."""
    second = lambda x: ndtr(x) - x * phi(x)
    e = -(second(hb) - second(-ha)) + (hb - ha) * (phi(ha) - phi(hb)) + ha * hb * (ndtr(hb) - ndtr(-ha))
    return np.where(hb > -ha, e, 0.0) - relu_mean(ha, 1.0) * relu_mean(hb, 1.0)


EDGE = 1e-13               # |rho| within EDGE of 1 uses the exact formulas for perfectly correlated units


def relu_cov(ha, hb, rho):
    """Cov(relu(U + ha), relu(V + hb)) for standard normal U, V with correlation rho, elementwise."""
    ha, hb, rho = np.broadcast_arrays(np.asarray(ha, float), np.asarray(hb, float), np.asarray(rho, float))
    top = np.arcsin(np.clip(rho, -1.0, 1.0))[..., None]
    th = 0.5 * top * (NODES + 1.0)
    s, c2 = np.sin(th), np.cos(th) ** 2
    f = (rho[..., None] - s) * np.exp(-(ha[..., None] ** 2 - 2.0 * ha[..., None] * hb[..., None] * s + hb[..., None] ** 2) / (2.0 * c2))
    out = rho * ndtr(ha) * ndtr(hb) + 0.5 * top[..., 0] * (f @ WEIGHTS) / (2.0 * np.pi)
    out = np.where(rho >= 1.0 - EDGE, _at_plus_one(ha, hb), out)
    return np.where(rho <= -1.0 + EDGE, _at_minus_one(ha, hb), out)


def relu_cov_slope(ha, hb, rho):
    """d relu_cov / d rho = Phi2(ha, hb; rho) = P(U > -ha, V > -hb)."""
    ha, hb, rho = np.broadcast_arrays(np.asarray(ha, float), np.asarray(hb, float), np.asarray(rho, float))
    top = np.arcsin(np.clip(rho, -1.0, 1.0))[..., None]
    th = 0.5 * top * (NODES + 1.0)
    s, c2 = np.sin(th), np.cos(th) ** 2
    f = np.exp(-(ha[..., None] ** 2 - 2.0 * ha[..., None] * hb[..., None] * s + hb[..., None] ** 2) / (2.0 * c2))
    out = ndtr(ha) * ndtr(hb) + 0.5 * top[..., 0] * (f @ WEIGHTS) / (2.0 * np.pi)
    out = np.where(rho >= 1.0 - EDGE, ndtr(np.minimum(ha, hb)), out)
    return np.where(rho <= -1.0 + EDGE, np.maximum(ndtr(ha) + ndtr(hb) - 1.0, 0.0), out)


def hidden_law(mean_pre, std_pre, corr):
    """Mean vector and covariance matrix of h = relu(pre) for Gaussian pre-activations with the given means,
    standard deviations and correlation matrix."""
    hh = mean_pre / std_pre
    mean_h = relu_mean(hh, std_pre)
    r = np.clip(corr, -1.0, 1.0).copy()
    np.fill_diagonal(r, 0.0)
    cov = relu_cov(hh[:, None], hh[None, :], r) * np.outer(std_pre, std_pre)
    cov = 0.5 * (cov + cov.T)
    np.fill_diagonal(cov, relu_var(hh, std_pre))
    return mean_h, cov


def first_layer(W1, b1, mu, Sigma):
    """Exact mean and covariance of z1 = W1 x + b1 for x ~ N(mu, Sigma)."""
    return W1 @ mu + b1, W1 @ Sigma @ W1.T


def constants(W1, b1, g1, be1, W2, b2, mu, Sigma):
    """The four normalisation constants under N(mu, Sigma), and the law of the hidden layer."""
    m1, S1 = first_layer(W1, b1, mu, Sigma)
    v1 = np.diag(S1).copy()
    corr = S1 / np.sqrt(np.outer(v1, v1))
    mean_h, cov_h = hidden_law(be1, g1, corr)          # after normalisation: mean be1, standard deviation g1
    m2 = W2 @ mean_h + b2
    v2 = np.sum((W2 @ cov_h) * W2, axis=1)
    return {"m1": m1, "v1": v1, "m2": m2, "v2": v2, "corr": corr, "mean_h": mean_h, "cov_h": cov_h}


def hidden_law_under(a, mu, Sigma):
    """Law of the hidden layer of the network `a` (with the constants it has) when x ~ N(mu, Sigma)."""
    z_mean, S1 = first_layer(a["W1"], a["b1"], mu, Sigma)
    sd = np.sqrt(np.diag(S1))
    corr = S1 / np.outer(sd, sd)
    scale = a["g1"] / np.sqrt(a["v1"])
    return hidden_law(scale * (z_mean - a["m1"]) + a["be1"], scale * sd, corr)


def best_second_layer(a, mean_h, cov_h, rank):
    """The rank-limited second layer that minimises the expected squared output error when the hidden layer has
    the given mean and covariance: project the normalised second layer on the leading principal directions of
    the output covariance, and choose the bias so that the mean output is unchanged."""
    d = a["g2"] / np.sqrt(a["v2"])
    G = (a["W2"] * d[:, None]) @ cov_h @ (a["W2"] * d[:, None]).T
    G = 0.5 * (G + G.T)
    lam, Q = np.linalg.eigh(G)
    P = Q[:, ::-1][:, :rank]
    U = P / d[:, None]
    V = P.T @ (a["W2"] * d[:, None])
    b = a["b2"] + (a["W2"] - U @ V) @ mean_h
    return {"U": U, "V": V, "b": b}


def expected_error(a, second, mean_h, cov_h):
    """Exact expected relative error of a candidate second layer when the hidden layer has the given law
    (numerator: E |y' - y|^2; denominator: trace of the output covariance)."""
    d = a["g2"] / np.sqrt(a["v2"])
    dW = (second["U"] @ second["V"] - a["W2"]) * d[:, None]
    shift = d * ((second["U"] @ second["V"] - a["W2"]) @ mean_h + second["b"] - a["b2"])
    Wn = a["W2"] * d[:, None]
    return float((np.sum((dW @ cov_h) * dW) + shift @ shift) / np.sum((Wn @ cov_h) * Wn))
