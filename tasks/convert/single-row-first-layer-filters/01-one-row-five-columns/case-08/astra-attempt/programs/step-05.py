# WHY: Write the chosen weight-only design and verify its numerical invariants,
# including the small effect of the network's float32 conversion.
import numpy as np
from pathlib import Path
D=np.load("/work/source_weights.npz")
T=np.load("/work/norm_preserving_projection.npz")
M=np.load("/work/kernel_metric.npz")
w=np.array(T["conv1_w"],dtype=np.float64,copy=True)
b=np.array(D["conv1_b"],dtype=np.float64,copy=True)
assert w.shape==(32,3,1,5) and b.shape==(32,)
assert np.isfinite(w).all() and np.isfinite(b).all()
assert max(np.abs(w).max(),np.abs(b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
src=D["conv1_w"].reshape(32,3,15)
cast=w.astype(np.float32).astype(np.float64).reshape(32,3,5)
def n2(a,S):
    return np.einsum("oci,cd,ij,odj->o",a,M["RGB"],S,a)
print("File:",Path("/work/answer.npz").stat().st_size,"bytes")
print("Dtypes:",w.dtype,b.dtype)
print("Maximum coefficient magnitude:",max(np.abs(w).max(),np.abs(b).max()))
print("Biases identical:",np.array_equal(b,D["conv1_b"]))
print("Float32 DC maximum error:",
      np.max(np.abs(cast.sum(axis=2)-src.sum(axis=2))))
print("Float32 relative squared-norm maximum error:",
      np.max(np.abs(n2(cast,M["Q"])/n2(src,M["C"])-1)))
print("Network evaluations performed: none.")
