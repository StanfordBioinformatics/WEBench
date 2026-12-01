# WHY: Construct the repair analytically from weights, certify bounds and
# dyadic arithmetic, and prepare inputs for optional metered verification.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

A1 = np.array(W["source_W1"], dtype=np.float64)
c1 = np.array(W["source_b1"], dtype=np.float64)
A2 = np.array(W["source_W2"], dtype=np.float64)
c2 = np.array(W["source_b2"], dtype=np.float64)
P = np.array(W["predicate_weights"], dtype=np.float64)
t = np.array(W["thresholds"], dtype=np.float64)
head = np.array(W["source_head"], dtype=np.float64)
bias = np.array(W["source_bias"], dtype=np.float64)
selector = np.array(W["selector"])
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.flatnonzero(selector)[0])
assert np.array_equal(t, np.rint(t))

# A lattice certificate: each h1 coordinate is a multiple of its column gcd.
twice = 2 * np.vstack([A1, c1])
assert np.array_equal(twice, np.rint(twice))
lattice = np.gcd.reduce(np.abs(twice.astype(np.int64)), axis=0) / 2
assert np.array_equal(lattice[:, None] * P,
                      np.rint(lattice[:, None] * P))

# Interval bounds over the entire input box [0,1]^16, not point evaluations.
h1_lo = np.maximum(c1 + np.minimum(A1, 0).sum(axis=0), 0)
h1_hi = np.maximum(c1 + np.maximum(A1, 0).sum(axis=0), 0)
h2_hi = np.maximum(c2 + h1_hi @ np.maximum(A2, 0)
                       + h1_lo @ np.minimum(A2, 0), 0)
M = float(np.ceil(h2_hi[j]) + 1)

D = {
    "W1": A1.copy(), "b1": c1.copy(),
    "W2": np.zeros((16, 22)), "b2": np.zeros(22),
    "W3": np.zeros((22, 17)), "b3": np.zeros(17),
    "W4": np.zeros((17, 17)), "b4": np.zeros(17),
    "W5": np.zeros((17, 12)), "b5": np.zeros(12),
    "W6": head.copy(), "b6": bias.copy(),
}
D["W2"][:, :12] = A2
D["b2"][:12] = c2
for i in range(5):
    a = 12 + 2*i
    # For integer score s, these two activations differ by 1[s >= t_i].
    D["W2"][:, a:a+2] = P[:, i:i+1]
    D["b2"][a:a+2] = [1-t[i], -t[i]]

D["W3"][:12, :12] = np.eye(12)
D["W3"][12::2, 12:] = 1
D["W3"][13::2, 12:] = -1
D["b3"][12:] = -np.arange(5)
# The last five coordinates are ReLU(N-k), k=0,...,4.

D["W4"][:12, :12] = np.eye(12)
D["W4"][12:, 12] = [1, -2, 2, -2, 2]
# Coordinate 12 is exactly the odd-parity bit for N in {0,...,5}.

D["W5"][:12, :12] = np.eye(12)
D["W5"][12, j] = -M
# ReLU(h2_j - M*parity) preserves h2_j or zeros it as required.

# Interval-only arithmetic audit. Every parameter is a multiple of 1/4.
# At layer k, all possible intermediates lie on lattice 4^(-k).
# Bounding absolute sums in lattice units below 2^53 certifies exact float64
# products and sums, independent of summation order.
def arithmetic_certificate(label, layers):
    lo, hi = np.zeros(16), np.ones(16)
    resolution = 1.0
    largest = 0.0
    for k, (A, b) in enumerate(layers):
        assert np.array_equal(4*A, np.rint(4*A))
        assert np.array_equal(4*b, np.rint(4*b))
        resolution /= 4
        abs_sum = np.maximum(np.abs(lo), np.abs(hi)) @ np.abs(A) + np.abs(b)
        scaled_bound = float(abs_sum.max() / resolution)
        assert scaled_bound < 2**53
        largest = max(largest, scaled_bound)
        pos, neg = np.maximum(A, 0), np.minimum(A, 0)
        new_lo = lo @ pos + hi @ neg + b
        new_hi = hi @ pos + lo @ neg + b
        if k < len(layers)-1:
            new_lo, new_hi = np.maximum(new_lo, 0), np.maximum(new_hi, 0)
        lo, hi = new_lo, new_hi
    print(label, "maximum absolute-sum bound in lattice units:", largest)

arithmetic_certificate("source", [(A1, c1), (A2, c2), (head, bias)])
arithmetic_certificate("target", [(D[f"W{k}"], D[f"b{k}"]) for k in range(1, 7)])

assert all(a.dtype == np.float64 for a in D.values())
assert sum(a.size for a in D.values()) == 1585
np.savez("/work/answer.npz", **D)
rng = np.random.default_rng(202603)
probes = np.vstack([np.zeros((1,16)), np.ones((1,16)),
                   rng.integers(0, 2, size=(14,16))]).astype(np.float64)
np.save("/work/probe_inputs.npy", probes)
print("Selected feature:", j)
print("Hidden1 lattice:", lattice)
print("Selected-feature upper bound:", h2_hi[j], "; gate strength:", M)
print("Saved /work/answer.npz and 16 probe inputs.")
