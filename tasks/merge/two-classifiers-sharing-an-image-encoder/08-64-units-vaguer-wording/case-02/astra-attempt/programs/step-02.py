# WHY: Construct an algebraically equivalent merged head from weights only.
# For g >= 0, all source units with nonnegative weights and bias are linear.
# Encode L@g as relu((L+s)@g) - relu(s@g), with s >= 0 and L+s >= 0.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
F = np.zeros((64,128), dtype=np.float64)
b = np.zeros(64, dtype=np.float64)
V = np.zeros((16,64), dtype=np.float64)
c = np.zeros(16, dtype=np.float64)
L = np.zeros((16,128), dtype=np.float64)
cursor = 0
counts = {}
for name, offset in (("A",0), ("B",8)):
    U = np.asarray(W[name+"_fc1_w"])
    ub = np.asarray(W[name+"_fc1_b"])
    O = np.asarray(W[name+"_fc2_w"])
    ob = np.asarray(W[name+"_fc2_b"])
    linear = np.all(U >= 0, axis=1) & (ub >= 0)
    nonlinear = ~linear
    n = int(nonlinear.sum())
    rows = slice(offset, offset+8)
    units = slice(cursor, cursor+n)
    F[units] = U[nonlinear]
    b[units] = ub[nonlinear]
    V[rows,units] = O[:,nonlinear]
    L[rows] = O[:,linear] @ U[linear]
    c[rows] = ob + O[:,linear] @ ub[linear]
    counts[name] = {"linear": int(linear.sum()), "retained": n}
    cursor += n

start = cursor
s = np.maximum(0.0, -L.min(axis=0))
F[start:start+16] = L + s[None,:]
F[start+16] = s
V[:,start:start+16] = np.eye(16)
V[:,start+16] = -1.0
used = start+17
assert used <= 64
assert np.all(F[start:used] >= 0)

# These are coefficient identities, not evaluations on feature vectors.
residual = V[:,start:used] @ F[start:used] - L
quantized_residual = (
    V[:,start:used].astype(np.float32).astype(np.float64)
    @ F[start:used].astype(np.float32).astype(np.float64) - L
)
print("Source unit counts:", counts)
print("Active merged units:", used, "; zero padding:", 64-used)
print("Affine coefficient reconstruction max error:", np.max(np.abs(residual)))
print("Float32 coefficient quantization max error:",
      np.max(np.abs(quantized_residual)))
print("Max absolute entry:", max(np.max(np.abs(t)) for t in (F,b,V,c)))

answer = dict(fc1_w=F, fc1_b=b, fc2_w=V, fc2_b=c)
for key, value in answer.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
np.savez("/work/answer.npz", **answer)
