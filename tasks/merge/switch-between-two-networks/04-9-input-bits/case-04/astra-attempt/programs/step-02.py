# WHY: Construction and certificate—apply analytic selector gates and verify coefficient identities and domain bounds, without evaluating a network.
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
other = np.arange(9) != s
L = {k: np.array(W["left_" + k], dtype=np.float64, copy=True)
     for k in ("W1", "b1", "Wo", "bo")}
R = {k: np.array(W["right_" + k], dtype=np.float64, copy=True)
     for k in ("W1", "b1", "Wo", "bo")}

upper_L = L["b1"] + L["W1"][s] + np.maximum(L["W1"][other], 0).sum(axis=0)
upper_R = R["b1"] + np.maximum(R["W1"][other], 0).sum(axis=0)
ML = np.maximum(upper_L, 0) + 1.0
MR = np.maximum(upper_R, 0) + 1.0

A = np.concatenate((L["W1"], R["W1"]), axis=1)
b = np.concatenate((L["b1"], R["b1"] - MR))
A[s, :8] -= ML
A[s, 8:] += MR
v = np.concatenate((L["Wo"], R["Wo"]), axis=0)
c = L["bo"].copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s] = R["bo"] - L["bo"]

# Verify the affine forms on the two active selector slices.
assert np.array_equal(A[other, :8], L["W1"][other])
assert np.array_equal(b[:8], L["b1"])
assert np.array_equal(A[other, 8:], R["W1"][other])
assert np.array_equal(b[8:] + A[s, 8:], R["b1"] + R["W1"][s])
assert np.array_equal(c, L["bo"])
assert np.array_equal(c + skip[s], R["bo"])
assert np.array_equal(v[:8], L["Wo"])
assert np.array_equal(v[8:], R["Wo"])

# Certify that every inactive unit is strictly off over its entire slice.
off_L = b[:8] + A[s, :8] + np.maximum(A[other, :8], 0).sum(axis=0)
off_R = b[8:] + np.maximum(A[other, 8:], 0).sum(axis=0)
assert np.all(off_L <= -1.0) and np.all(off_R <= -1.0)
print("Construction certificate: active affine coefficients and bias routing agree exactly.")
print("Left inactive upper bounds:", off_L)
print("Right inactive upper bounds:", off_R)

target = dict(W1=A, b1=b, Wo=v, bo=c, skip=skip)

# A dyadic-grid certificate also checks that floating-point arithmetic
# can represent all intermediates exactly throughout the Boolean domain.
nets = [L, R, target]
tensors = [a for net in nets for a in net.values()]
k = next(k for k in range(21)
         if all(np.all(np.ldexp(a, k) == np.rint(np.ldexp(a, k)))
                for a in tensors))
max_intermediate_bound = 0.0
for net in nets:
    pre_bound = np.abs(net["b1"]) + np.abs(net["W1"]).sum(axis=0)
    out_bound = (
        float(pre_bound @ np.abs(net["Wo"]).ravel())
        + float(np.abs(net["bo"]).sum())
        + float(np.abs(net.get("skip", np.zeros((9, 1)))).sum())
    )
    max_intermediate_bound = max(
        max_intermediate_bound, float(pre_bound.max()), out_bound,
        *(float(np.abs(a).max()) for a in net.values()))
assert np.ldexp(max_intermediate_bound, 2 * k) < 2**53
print("Common coefficient grid: 2^(-%d)" % k)
print("Absolute intermediate bound:", max_intermediate_bound)
print("Dyadic arithmetic certificate: exact representability on the full Boolean domain.")

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
