# WHY: Construct an algebraic merge using g >= 0. Retain every nonlinear
# unit; collapse always-active units into an affine map M g + c.
# Represent M as (M + 1*s) - 1*s with nonnegative incoming weights,
# so the replacement linear units remain unchanged by ReLU.
import numpy as np

S = np.load("/work/source_weights.npz")
fw = np.zeros((56,128), dtype=np.float64)
fb = np.zeros(56, dtype=np.float64)
vw = np.zeros((15,56), dtype=np.float64)
vb = np.zeros(15, dtype=np.float64)
M = np.zeros((15,128), dtype=np.float64)
cursor = 0
for name, start, k in (("A",0,9), ("B",9,6)):
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, d = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    fw[cursor:cursor+n] = U[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[start:start+k,cursor:cursor+n] = V[:,nonlinear]
    M[start:start+k] = V[:,linear] @ U[linear]
    vb[start:start+k] = d + V[:,linear] @ b[linear]
    cursor += n

shift = np.maximum(0.0, -M.min(axis=0))
fw[cursor:cursor+15] = M + shift[None,:]
vw[:,cursor:cursor+15] = np.eye(15)
fw[cursor+15] = shift
vw[:,cursor+15] = -1.0

assert cursor == 33
assert np.min(fw[cursor:cursor+16]) >= 0
assert np.all(np.isfinite(fw)) and np.all(np.isfinite(vb))
np.savez("/work/answer.npz", fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)

# These are weight-product identities, not network evaluations.
reconstructed = vw[:,cursor:cursor+16] @ fw[cursor:cursor+16]
rounded = (vw[:,cursor:cursor+16].astype(np.float32).astype(np.float64)
           @ fw[cursor:cursor+16].astype(np.float32).astype(np.float64))
print("Used units:", cursor+16, "; zero padding:", 56-cursor-16)
print("Max linear coefficient reconstruction error:",
      np.max(np.abs(reconstructed-M)))
print("Max coefficient error after float32 storage:",
      np.max(np.abs(rounded-M)))
print("Max absolute submitted weights/biases:",
      max(np.max(np.abs(a)) for a in (fw,fb,vw,vb)))
print("Linear map range:", M.min(), M.max())
print("Folded bias range:", vb.min(), vb.max())
