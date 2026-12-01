"""Families convert-exact-depth (design T07) and convert-exact-slack (design T08), protocol v5.4, category Convert.

Source: a ReLU network on a box,
    h0 = x,  hj = relu(src_Wj h(j-1) + src_bj)  (j = 1..L),  y = src_V hL + src_c.
Target: a fixed stack of non-ReLU layers whose weights the solver writes,
    g0 = x,  z_k = A_k g_(k-1) + b_k,  g_k = f_k(z_k)  (k = 1..K_h),  then a head.
Layer types (code):
    1 absolute value  g = |z|
    2 triangle wave   g = |z - 2 floor(z/2 + 1/2)|        (period 2, values in [0, 1])
    3 Snake           g = z + sin(z)^2
    4 sine            g = sin(z)
    5 softsign        g = z / (1 + |z|)
    6 product         z has 2n entries, g[i] = z[i] * z[n + i]
A tied layer has no matrix of its own: A_k is the array A_(k-1).
Heads: 0 linear, y = V g + c; 1 max-minus-mean over three channels per output,
    u = V g + c (3o entries), y_j = max(u[3j..3j+2]) - mean(u[3j..3j+2]).

Identities that make an exact (or 1e-5-exact) conversion possible; all are checked in generate.py selftest:
    abs       relu(t) = (t + |t|)/2;  |t + M| = t + M when t >= -M               (exact)
    triangle  tri(t/S) = |t|/S for |t| <= S;  tri(q) = q for q in [0, 1];
              |q| - |q - 1| = tri(q) - 1 + q for q in [-1, 2]                     (exact)
    product   t * 1 = t                                                           (exact)
    head      max(a + r, -a + r, -2r) - 0 = r + |a| when 3r >= -|a|               (exact)
    Snake     snake(pi/4 + e t) = pi/4 + 1/2 + 2 e t - (2/3)(e t)^3 + ...,
              relative error <= (e t)^2/3                                          (small signal; an exact
              two-channel form exists, (snake(t) - snake(-t))/2 = t)
    sine      sin(e t) = e t (1 - (e t)^2/6 + ...), relative error <= (e t)^2/6   (small signal; no exact form)
    softsign  softsign(e t) = e t / (1 + e |t|), relative error <= e |t|          (small signal; no exact
              one-layer form)
Every kink of the source must therefore come from an absolute-value layer, a triangle layer or the head.
"""
import numpy as np

ABS, TRI, SNAKE, SIN, SOFTSIGN, PROD = 1, 2, 3, 4, 5, 6
TYPE_NAME = {ABS: "absolute value", TRI: "triangle wave", SNAKE: "Snake", SIN: "sine", SOFTSIGN: "softsign", PROD: "product"}
HEAD_LINEAR, HEAD_MAXMEAN = 0, 1
TOL = 1e-5          # relative-error gate
CAP = 1e15          # largest magnitude allowed in a submitted array
SAMPLE_CAP = 16


def tri(z):
    return np.abs(z - 2.0 * np.floor(z / 2.0 + 0.5))


def activation(code, z):
    if code == ABS:
        return np.abs(z)
    if code == TRI:
        return tri(z)
    if code == SNAKE:
        return z + np.sin(z) ** 2
    if code == SIN:
        return np.sin(z)
    if code == SOFTSIGN:
        return z / (1.0 + np.abs(z))
    raise ValueError("unknown layer type %r" % (code,))


def source_layers(arrays):
    L = sum(1 for k in arrays if k.startswith("src_W"))
    return [(np.asarray(arrays["src_W%d" % j], dtype=np.float64), np.asarray(arrays["src_b%d" % j], dtype=np.float64)) for j in range(1, L + 1)]


def source_forward(arrays, X, upto=None):
    """Outputs of the source on the rows of X. With upto=j, the pre-activations of hidden layer j instead."""
    h = np.asarray(X, dtype=np.float64)
    for j, (Wj, bj) in enumerate(source_layers(arrays), start=1):
        u = h @ Wj.T + bj
        if upto == j:
            return u
        h = np.maximum(u, 0.0)
    return h @ np.asarray(arrays["src_V"], dtype=np.float64).T + np.asarray(arrays["src_c"], dtype=np.float64)


def target_shapes(spec):
    """spec: {"d", "o", "types", "tied", "widths", "head"}. Names and shapes of the submitted arrays."""
    shapes, prev = {}, int(spec["d"])
    for k, (t, tied, n) in enumerate(zip(spec["types"], spec["tied"], spec["widths"]), start=1):
        rows = 2 * n if t == PROD else n
        if not tied:
            shapes["A%d" % k] = (rows, prev)
        shapes["b%d" % k] = (rows,)
        prev = n
    out = int(spec["o"]) * (3 if spec["head"] == HEAD_MAXMEAN else 1)
    shapes["V"] = (out, prev)
    shapes["c"] = (out,)
    return shapes


def target_forward(spec, answer, X):
    g = np.asarray(X, dtype=np.float64)
    A = None
    for k, (t, tied, n) in enumerate(zip(spec["types"], spec["tied"], spec["widths"]), start=1):
        if not tied:
            A = np.asarray(answer["A%d" % k], dtype=np.float64)
        z = g @ A.T + np.asarray(answer["b%d" % k], dtype=np.float64)
        g = z[:, :n] * z[:, n:] if t == PROD else activation(t, z)
    u = g @ np.asarray(answer["V"], dtype=np.float64).T + np.asarray(answer["c"], dtype=np.float64)
    if spec["head"] == HEAD_MAXMEAN:
        u = u.reshape(len(u), int(spec["o"]), 3)
        return u.max(axis=2) - (u[:, :, 0] + u[:, :, 1] + u[:, :, 2]) / 3.0
    return u


def relative_error(target, source):
    return np.abs(target - source) / np.maximum(1.0, np.abs(source))
