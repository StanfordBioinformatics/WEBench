# WHY: Construct selector-gated hidden blocks and certify them using weight bounds and coefficient identities.
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lo = np.array(W["left_Wo"], dtype=np.float64, copy=True)
ro = np.array(W["right_Wo"], dtype=np.float64, copy=True)
lc = np.array(W["left_bo"], dtype=np.float64, copy=True)
rc = np.array(W["right_bo"], dtype=np.float64, copy=True)

mask = np.arange(11) != s
gate = 16.0
left_upper = lb + np.maximum(L[mask], 0.0).sum(axis=0)
right_active_bias = rb + R[s]
right_upper = right_active_bias + np.maximum(R[mask], 0.0).sum(axis=0)
assert np.all(left_upper < gate) and np.all(right_upper < gate)

gL = L.copy()
gR = R.copy()
gL[s] = -gate
gR[s] = gate
target = {
    "W1": np.concatenate((gL, gR), axis=1),
    "b1": np.concatenate((lb, right_active_bias - gate)),
    "Wo": np.concatenate((lo, ro), axis=0),
    "bo": lc.copy(),
    "skip": np.zeros((11, 1), dtype=np.float64),
}
target["skip"][s] = rc - lc

# Coefficient identities on each active selector slice, not input evaluations.
assert np.array_equal(target["W1"][mask, :10], L[mask])
assert np.array_equal(target["W1"][mask, 10:], R[mask])
assert np.array_equal(target["b1"][:10], lb)
assert np.array_equal(
    target["b1"][10:] + target["W1"][s, 10:], rb + R[s]
)
assert np.array_equal(target["bo"] + target["skip"][s], rc)

# Exact-arithmetic certificate: quarter-grid weights with small magnitudes.
# Preactivation sums have magnitude <= 12*32 = 384.
# Output accumulation magnitudes are <= 20*384*32 + 12*32 < 2**20.
# Every term is a multiple of 1/16, hence exactly representable in float64.
for a in [L, R, lb, rb, lo, ro, lc, rc, *target.values()]:
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.array_equal(4.0 * a, np.rint(4.0 * a))
    assert np.max(np.abs(a)) <= 32.0

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Left inactive upper bound:", float(np.max(left_upper - gate)))
print("Right inactive upper bound:", float(np.max(right_upper - gate)))
print("Active-slice coefficient identities: verified")
print("Quarter-grid exact-arithmetic certificate: verified")
print("No networks were run.")
