"""repair-twin-v2: shared arithmetic (trusted side; the solver never sees this file).

Network: y = W2 relu(W1 x + b1) + b2, one output. Every stored number of the original network is a small integer
times a power of two and the hidden inputs lie on the grid {k / GRID_DEN}, so the original outputs are exact in
float64 in any order of summation. Version 2 uses the networks, damage and hidden inputs of version 1 unchanged.
"""
from fractions import Fraction

import numpy as np

GRID_DEN = 8
GRID_MAX = 2
TOL = 1e-6
ENTRY_LIMIT = 1e6
INPUT_LIMIT = 64.0


def forward(W1, b1, W2, b2, X):
    X = np.asarray(X, dtype=np.float64)
    return np.maximum(X @ W1.T + b1, 0.0) @ W2.T + b2


def changed_units(W1, b1, given_W1, given_b1):
    """Indices of hidden units whose incoming row or bias differs from the given arrays in any entry."""
    return np.nonzero(np.any(W1 != given_W1, axis=1) | (b1 != given_b1))[0]


def perm_of(P):
    """Index map p of a permutation matrix: (P x)[a] = x[p[a]]."""
    return tuple(int(k) for k in np.argmax(np.asarray(P), axis=1))


def closure(gens):
    """All products of the generator index maps (the group), sorted."""
    d = len(gens[0])
    seen = {tuple(range(d))}
    frontier = [tuple(range(d))]
    while frontier:
        new = []
        for p in frontier:
            for q in gens:
                r = tuple(q[a] for a in p)
                if r not in seen:
                    seen.add(r)
                    new.append(r)
        frontier = new
    return sorted(seen)


def matrix(p):
    M = np.zeros((len(p), len(p)))
    M[np.arange(len(p)), list(p)] = 1.0
    return M


def projective_class(row, bias):
    """Exact class of (row, bias) up to a nonzero real factor; None for the zero vector."""
    vals = [Fraction(float(x)) for x in row] + [Fraction(float(bias))]
    k = next((i for i, x in enumerate(vals) if x != 0), None)
    if k is None:
        return None
    return tuple(x / vals[k] for x in vals)


def guarantee_counts(W1, b1, W2):
    """The stated guarantees, counted exactly on a network: rows of W1 that are zero, pairs of units with
    proportional (row, bias), and pairs with the same row and bias after multiplying by |W2[0,u]|."""
    W1, b1, v = np.asarray(W1, dtype=np.float64), np.asarray(b1, dtype=np.float64), np.abs(np.asarray(W2, dtype=np.float64)[0])
    h = len(b1)
    zero = int(np.sum(np.all(W1 == 0, axis=1)))
    classes = [projective_class(W1[u], b1[u]) for u in range(h)]
    seen = {}
    for c in classes:
        if c is not None:
            seen[c] = seen.get(c, 0) + 1
    proportional = int(sum(n * (n - 1) // 2 for n in seen.values()))
    keys = {}
    for u in range(h):
        k = tuple(Fraction(float(v[u])) * Fraction(float(x)) for x in W1[u]) + (Fraction(float(v[u])) * Fraction(float(b1[u])),)
        keys[k] = keys.get(k, 0) + 1
    same_key = int(sum(n * (n - 1) // 2 for n in keys.values()))
    return {"zero_rows": zero, "proportional_pairs": proportional, "same_normalized_key_pairs": same_key}
