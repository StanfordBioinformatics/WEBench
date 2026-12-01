# WHY: Construct the target analytically, and certify dyadic arithmetic using
# weight-only interval/lattice bounds. No network forward is computed.
import numpy as np
from fractions import Fraction

D = np.load("/work/source_arrays.npz")
R = lambda name: np.array(D[name], dtype=np.float64, copy=True)
sel = R("selector")
assert np.count_nonzero(sel) == 1 and sel.max() == 1
j = int(np.argmax(sel))
t = np.ceil(R("thresholds"))
P = R("predicate_weights")

u1 = np.maximum(R("source_b1") + np.maximum(R("source_W1"), 0).sum(axis=0), 0)
u2 = np.maximum(u1 @ np.maximum(R("source_W2"), 0) + R("source_b2"), 0)
M = float(2 ** int(np.ceil(np.log2(max(1.0, u2[j] + 1.0)))))
assert M > u2[j]

T = {}
T["W1"], T["b1"] = R("source_W1"), R("source_b1")
T["W2"] = np.zeros((20, 26), dtype=np.float64)
T["b2"] = np.zeros(26, dtype=np.float64)
T["W2"][:, :14] = R("source_W2")
T["b2"][:14] = R("source_b2")
for k in range(6):
    # On integer scores: relu(score-t+1)-relu(score-t) is the predicate bit.
    T["W2"][:, 14+2*k] = P[:, k]
    T["W2"][:, 15+2*k] = P[:, k]
    T["b2"][14+2*k] = 1-t[k]
    T["b2"][15+2*k] = -t[k]

T["W3"] = np.zeros((26, 20), dtype=np.float64)
T["b3"] = np.zeros(20, dtype=np.float64)
T["W3"][:14, :14] = np.eye(14)
for k in range(6):
    T["W3"][14+2*k, 14+k] = 1
    T["W3"][15+2*k, 14+k] = -1

T["W4"] = np.zeros((20, 20), dtype=np.float64)
T["b4"] = np.zeros(20, dtype=np.float64)
T["W4"][:14, :14] = np.eye(14)
T["W4"][14:, 14:] = 1
T["b4"][14:] = -np.arange(6, dtype=np.float64)

parity_coeff = np.array([1, -2, 2, -2, 2, -2], dtype=np.float64)
T["W5"] = np.zeros((20, 14), dtype=np.float64)
T["b5"] = np.zeros(14, dtype=np.float64)
T["W5"][:14, :] = np.eye(14)
T["W5"][14:, j] = -M * parity_coeff
T["W6"], T["b6"] = R("source_head"), R("source_bias")

# This is a scalar identity check, not a network evaluation on any input.
for n in range(7):
    p = sum(int(c) * max(n-k, 0) for k, c in enumerate(parity_coeff))
    assert p == n % 2
np.savez("/work/answer.npz", **T)
print("Constructed target; selected index:", j, "gate:", M, "bound:", u2[j])

# Exact rational upper bounds and common dyadic lattices certify that every
# multiply and partial sum stays exactly representable in binary64.
def F(v):
    return Fraction.from_float(float(v))

def grid_exp(a):
    return min(-(F(v).denominator.bit_length()-1) for v in np.asarray(a).flat)

def certify_affine(label, A, b, bounds, input_exp):
    e = min(input_exp + grid_exp(A), grid_exp(b))
    quantum = Fraction(2)**e
    abs_bounds = []
    out_bounds = []
    for k in range(A.shape[1]):
        abs_bounds.append(abs(F(b[k])) + sum(
            bounds[r] * abs(F(A[r, k])) for r in range(A.shape[0])))
        out_bounds.append(max(Fraction(0), F(b[k]) + sum(
            bounds[r] * max(Fraction(0), F(A[r, k])) for r in range(A.shape[0]))))
    units = max(abs_bounds) / quantum
    assert units < 2**53
    print(label, "lattice exponent", e, "max absolute-sum lattice units", float(units))
    return out_bounds, e

bounds, exponent = [Fraction(1)] * 16, 0
for layer in range(1, 7):
    bounds, exponent = certify_affine(
        f"target layer {layer}", T[f"W{layer}"], T[f"b{layer}"], bounds, exponent)

sb1, se1 = certify_affine("source hidden1", R("source_W1"), R("source_b1"),
                        [Fraction(1)]*16, 0)
sb2, se2 = certify_affine("source hidden2", R("source_W2"), R("source_b2"),
                        sb1, se1)
certify_affine("source head", R("source_head"), R("source_bias"), sb2, se2)
certify_affine("predicate scores", P, np.zeros(6), sb1, se1)

# Predetermined diagnostic inputs; no network is evaluated here.
rng = np.random.default_rng(205)
X = np.vstack([np.zeros((1,16)), np.ones((1,16)),
               np.eye(16)[:4], 1-np.eye(16)[:4],
               rng.integers(0, 2, size=(6,16))]).astype(np.float64)
np.save("/work/probe_inputs.npy", X)
