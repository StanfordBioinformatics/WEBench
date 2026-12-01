# WHY: Construct the repair from exact hinge identities and whole-domain bounds,
# without evaluating any network on individual inputs or fitting behavior.
import numpy as np
from math import gcd
from functools import reduce
from pathlib import Path

src = {k: np.array(W[k], dtype=np.float64, copy=True) for k in W}
A1, c1 = src["source_W1"], src["source_b1"]
A2, c2 = src["source_W2"], src["source_b2"]
P, t, sel = src["predicate_weights"], src["thresholds"], src["selector"]

assert np.array_equal(sel, (sel != 0).astype(np.float64))
assert np.count_nonzero(sel) == 1
selected = int(np.flatnonzero(sel)[0])
assert np.array_equal(t, np.ceil(t))

# Certify integer predicate scores using first-layer coefficient lattices.
assert np.all(A1 == np.rint(A1)) and np.all(c1 == np.rint(c1))
lattice = np.array([
    reduce(gcd, [abs(int(v)) for v in np.r_[A1[:, j], c1[j]]])
    for j in range(12)
], dtype=np.int64)
assert np.all(lattice[:, None] * P == np.rint(lattice[:, None] * P))

# Interval bounds over the entire box [0,1]^16, not activations at any input.
h1_upper = np.maximum(c1 + np.maximum(A1, 0).sum(axis=0), 0)
h2_upper = np.maximum(h1_upper @ np.maximum(A2, 0) + c2, 0)
M = float(np.ceil(h2_upper[selected]) + 1)

ans = {}
ans["W1"], ans["b1"] = A1.copy(), c1.copy()

# Layer 2: original h2 and the two hinges for each integer-score predicate.
ans["W2"] = np.zeros((12, 14), dtype=np.float64)
ans["b2"] = np.zeros(14, dtype=np.float64)
ans["W2"][:, :8] = A2
ans["b2"][:8] = c2
for i in range(3):
    ans["W2"][:, 8 + 2*i] = P[:, i]
    ans["W2"][:, 9 + 2*i] = P[:, i]
    ans["b2"][8 + 2*i] = 1 - t[i]
    ans["b2"][9 + 2*i] = -t[i]

# Layer 3: carry h2, then ReLU(S), ReLU(S-1), ReLU(S-2),
# where S is the sum of the three hinge differences.
ans["W3"] = np.zeros((14, 11), dtype=np.float64)
ans["b3"] = np.zeros(11, dtype=np.float64)
ans["W3"][:8, :8] = np.eye(8)
for i in range(3):
    ans["W3"][8 + 2*i, 8:11] = 1
    ans["W3"][9 + 2*i, 8:11] = -1
ans["b3"][8:11] = [0, -1, -2]

# Layer 4: parity p=S-2*ReLU(S-1)+2*ReLU(S-2).
# For integer S in {0,1,2,3}, this is respectively 0,1,0,1.
ans["W4"] = np.zeros((11, 11), dtype=np.float64)
ans["b4"] = np.zeros(11, dtype=np.float64)
ans["W4"][:8, :8] = np.eye(8)
ans["W4"][8:11, 8] = [1, -2, 2]

# Layer 5: preserve all other h2 coordinates; gate the selected coordinate.
ans["W5"] = np.zeros((11, 8), dtype=np.float64)
ans["b5"] = np.zeros(8, dtype=np.float64)
ans["W5"][:8, :8] = np.eye(8)
ans["W5"][8, selected] = -M

# Unchanged source head.
ans["W6"] = src["source_head"].copy()
ans["b6"] = src["source_bias"].copy()

# Exact-arithmetic certificate: all coefficients are multiples of 1/4.
# Propagate integer bounds on absolute products and partial sums, with
# denominator 4**layer. This bounds every input in the entire domain.
def dyadic_bounds(layers):
    bound = np.ones(layers[0][0].shape[0], dtype=object)
    denominator = 1
    maxima = []
    for a, b in layers:
        assert np.all(a * 4 == np.rint(a * 4))
        assert np.all(b * 4 == np.rint(b * 4))
        aq = np.rint(a * 4).astype(np.int64).astype(object)
        bq = np.rint(b * 4).astype(np.int64).astype(object)
        bound = bound @ np.abs(aq) + np.abs(bq) * denominator
        denominator *= 4
        maxima.append(int(max(bound)))
    assert max(maxima) < 2**53
    return maxima

target_bounds = dyadic_bounds([
    (ans[f"W{i}"], ans[f"b{i}"]) for i in range(1, 7)
])
source_bounds = dyadic_bounds([
    (A1, c1), (A2, c2), (src["source_head"], src["source_bias"])
])
predicate_bounds = dyadic_bounds([(A1, c1), (P, np.zeros(3))])

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **ans)

print("Selected feature (zero-based):", selected)
print("First-layer lattice divisors:", lattice)
print("Whole-domain h1 upper bounds:", h1_upper)
print("Whole-domain h2 upper bounds:", h2_upper)
print("Suppression M:", M)
print("Target dyadic numerator bounds:", target_bounds)
print("Source dyadic numerator bounds:", source_bounds)
print("Predicate dyadic numerator bounds:", predicate_bounds)
print("Saved /work/answer.npz; parameters:", sum(a.size for a in ans.values()))
print("No network executions or behavioral fitting performed.")
