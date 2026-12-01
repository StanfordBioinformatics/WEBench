# WHY: Construct the integer network by positive ReLU rescaling and bound weight-rounding and evaluation error uniformly over [-4,4]^6.
import numpy as np

p = np.load("/work/primitive.npz")
s1, s2 = p["s1"], p["s2"]
scale = np.asarray(W["out_scale"])
assert np.all(s1 > 0) and np.all(s2 > 0)

ans = {
    "A1": p["P1"][:,:6].copy(),
    "a1": p["P1"][:,6].copy(),
    "A2": p["P2"][:,:6].copy(),
    "a2": p["P2"][:,6].copy(),
    "A3": np.rint(p["C3"]),
    "a3": np.rint(p["c3"]),
}
for key, value in ans.items():
    assert value.dtype == np.float64
    assert np.all(value == np.rint(value))
    assert np.max(np.abs(value)) <= 127
np.savez("/work/answer.npz", **ans)

# Source-coordinate representation of the integer candidate.
reconstructed = {
    "W1": s1[:,None]*ans["A1"],
    "b1": s1*ans["a1"],
    "W2": s2[:,None]*ans["A2"]/s1[None,:],
    "b2": s2*ans["a2"],
    "W3": scale[:,None]*ans["A3"]/s2[None,:],
    "b3": scale*ans["a3"],
}
# Generous roundoff allowance for these short products, sums and divisions.
g = 32*np.finfo(np.float64).eps
residual = {}
for key, value in reconstructed.items():
    raw = np.abs(np.asarray(W[key])-value)
    residual[key] = raw + g*(np.abs(W[key])+np.abs(value))
    print(key, "maximum reconstruction residual:", float(np.max(raw)))

# Uniform magnitude bounds, not activations at particular inputs.
input_bound = np.full(6, 4.0)
integer_h1_bound = np.abs(ans["A1"])@input_bound + np.abs(ans["a1"])
integer_h2_bound = np.abs(ans["A2"])@integer_h1_bound + np.abs(ans["a2"])
target_h1_bound = s1*integer_h1_bound
target_h2_bound = s2*integer_h2_bound

err1 = residual["W1"]@input_bound + residual["b1"]
err2 = np.abs(W["W2"])@err1 + residual["W2"]@target_h1_bound + residual["b2"]
err3 = np.abs(W["W3"])@err2 + residual["W3"]@target_h2_bound + residual["b3"]

# Propagate a conservative float64 evaluation-rounding allowance.
source_bound1 = np.abs(W["W1"])@input_bound + np.abs(W["b1"])
source_bound2 = np.abs(W["W2"])@source_bound1 + np.abs(W["b2"])
source_bound3 = np.abs(W["W3"])@source_bound2 + np.abs(W["b3"])
fp1 = g*source_bound1
fp2 = np.abs(W["W2"])@fp1 + g*(np.abs(W["W2"])@(source_bound1+fp1)+np.abs(W["b2"]))
fp3 = np.abs(W["W3"])@fp2 + g*(np.abs(W["W3"])@(source_bound2+fp2)+np.abs(W["b3"]))
total_bound = 4*(err3 + fp3 + g*source_bound3)
print("Uniform discrepancy bound by output, with extra safety factor:", total_bound)
print("Maximum submitted magnitude:", max(float(np.max(np.abs(a))) for a in ans.values()))
assert np.all(total_bound < 1e-6)
print("Saved /work/answer.npz")
