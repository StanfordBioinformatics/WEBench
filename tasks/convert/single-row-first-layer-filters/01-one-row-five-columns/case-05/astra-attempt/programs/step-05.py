# WHY: Write the final weight-only conversion with DC-protected spectral-energy normalization.
import numpy as np

z = np.load("/work/source_weights.npz")
s = np.load("/work/design_stats.npz")
w = z["conv1_w"]
b = z["conv1_b"].astype(np.float64)
projected = s["projected"]
base = s["base"]
R0, Q = s["R0"], s["Q"]

def energy(a):
    return np.einsum("oci,cd,ij,odj->o",a,Q,R0,a)

ep = energy(projected)
gain = np.sqrt(s["source_energy"]/ep)
v = base + gain[:,None,None]*(projected-base)
answer_w = np.asarray(v[:,:,None,:],dtype=np.float64)

assert answer_w.shape == (32,3,1,5)
assert b.shape == (32,)
assert np.isfinite(answer_w).all() and np.isfinite(b).all()
assert max(np.abs(answer_w).max(),np.abs(b).max()) <= 1e6
assert np.array_equal(b,z["conv1_b"])

np.savez("/work/answer.npz",conv1_w=answer_w,conv1_b=b)

dc_error = np.max(np.abs(answer_w.sum(axis=(2,3))-w.sum(axis=(2,3))))
ratio = np.sqrt(energy(v)/s["source_energy"])
print("Saved /work/answer.npz")
print("DC coefficient maximum absolute discrepancy:",dc_error)
print("Biases unchanged:",np.array_equal(b,z["conv1_b"]))
print("Gain range:",gain.min(),gain.max())
print("Final/source metric norm ratios:",np.round(ratio,4))
print("Maximum absolute submitted weight:",np.abs(answer_w).max())
print("No network executions or photographic agreement tests were performed.")
