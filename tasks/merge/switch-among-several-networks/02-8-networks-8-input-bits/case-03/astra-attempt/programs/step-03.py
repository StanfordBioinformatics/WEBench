# WHY: Construct the merge analytically from weights, certify routing bounds,
# and prepare Boolean inputs for EXECUTE-only verification. No network is run.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors = np.asarray(W["selector_bits"], dtype=np.int64)
assert selectors.shape == (3,) and len(set(selectors.tolist())) == 3

Aout = np.zeros((8, 28), dtype=np.float64)
aout = np.zeros(28, dtype=np.float64)
vout = np.zeros((28, 1), dtype=np.float64)
skip = np.zeros((8, 1), dtype=np.float64)
betas = np.array([W[f"net{c}_bo"][0] for c in range(8)], dtype=np.float64)

routing_slacks = []
for c in range(8):
    A = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    a = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(upper, 0.0) + 1.0
    bits = np.array([(c >> t) & 1 for t in range(3)], dtype=np.float64)

    # Subtract M * [popcount(c) + sum_t (1-2*c_t)*x[selectors[t]]].
    A[selectors, :] -= (1.0 - 2.0 * bits)[:, None] * M[None, :]
    a -= bits.sum() * M

    sl = slice(3*c, 3*c+3)
    Aout[:, sl] = A
    aout[sl] = a
    vout[sl, :] = W[f"net{c}_Wo"]
    routing_slacks.extend((M - upper).tolist())

# Boolean Möbius transform of output-bias weights, not behavioral fitting.
alpha = betas.copy()
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            alpha[mask] -= alpha[mask ^ (1 << t)]

bo = np.array([alpha[0]], dtype=np.float64)
for t, coordinate in enumerate(selectors):
    skip[coordinate, 0] = alpha[1 << t]

k = 24
for mask in range(8):
    subset = [t for t in range(3) if mask & (1 << t)]
    if len(subset) >= 2:
        Aout[selectors[subset], k] = 1.0
        aout[k] = 1.0 - len(subset)
        vout[k, 0] = alpha[mask]
        k += 1
assert k == 28
assert min(routing_slacks) >= 1.0

# Verify the weight-only Möbius transform by its algebraic inverse.
recovered_biases = alpha.copy()
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            recovered_biases[mask] += recovered_biases[mask ^ (1 << t)]
assert np.array_equal(recovered_biases, betas)

tensors = dict(W1=Aout, b1=aout, Wo=vout, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)

X = np.array(list(itertools.product((0.0, 1.0), repeat=8)), dtype=np.float64)
codes = (X[:, selectors] @ np.array([1, 2, 4])).astype(np.int64)
for c in range(8):
    route_inputs = X[codes == c]
    assert route_inputs.shape == (32, 8)
    for batch in range(4):
        np.save(f"/work/inputs_c{c}_b{batch}.npy",
                route_inputs[8*batch:8*(batch+1)])

print("Saved /work/answer.npz")
print("Minimum inactive-route preactivation margin:", min(routing_slacks))
print("Bias Möbius coefficients:", alpha)
print("Hidden units: 24 routed source units + 4 bias units")
print("Prepared 32 batches covering all 256 Boolean inputs.")
