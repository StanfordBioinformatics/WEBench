# WHY: Algebraically merge always-active units; retain every nonlinear unit unchanged.
# This construction uses weights only and preserves both heads' logits in real arithmetic.
import numpy as np

S = np.load("/work/source_weights.npz")
Uout = np.zeros((64,128), dtype=np.float64)
bout = np.zeros(64, dtype=np.float64)
Vout = np.zeros((17,64), dtype=np.float64)
cout = np.zeros(17, dtype=np.float64)
M = np.zeros((17,128), dtype=np.float64)
cursor = 0
rowstart = 0
for name, K in (("A",8),("B",9)):
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (U >= 0).all(axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    rows = slice(rowstart,rowstart+K)
    cols = slice(cursor,cursor+n)
    Uout[cols] = U[nonlinear]
    bout[cols] = b[nonlinear]
    Vout[rows,cols] = V[:,nonlinear]
    M[rows] = V[:,linear] @ U[linear]
    cout[rows] = c + V[:,linear] @ b[linear]
    print(name, "always-active:", int(linear.sum()), "retained nonlinear:", n)
    cursor += n
    rowstart += K

# For any g >= 0, ReLU((M_i+s)g) - ReLU(sg) = M_i g.
shift = np.maximum(0.0, -M.min(axis=0))
Uout[cursor:cursor+17] = M + shift
Vout[:,cursor:cursor+17] = np.eye(17)
Uout[cursor+17] = shift
Vout[:,cursor+17] = -1.0

assert cursor+18 <= 64
assert np.all(Uout[cursor:cursor+18] >= 0)
identity_error = np.max(np.abs(
    Vout[:,cursor:cursor+18] @ Uout[cursor:cursor+18] - M))
quantized_error = np.max(np.abs(
    Vout[:,cursor:cursor+18].astype(np.float32).astype(np.float64)
    @ Uout[cursor:cursor+18].astype(np.float32).astype(np.float64) - M))
print("Active units:", cursor+18)
print("Affine matrix identity residual:", identity_error)
print("Affine matrix residual after float32 weight conversion:", quantized_error)

answer = dict(fc1_w=Uout, fc1_b=bout, fc2_w=Vout, fc2_b=cout)
for k,v in answer.items():
    assert v.dtype == np.float64 and np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
    print(k, v.shape, "maximum magnitude", np.max(np.abs(v)))
np.savez("/work/answer.npz", **answer)

# Fixed procedural validation images, not used to choose or fit weights.
rng = np.random.default_rng(402)
images = np.zeros((4,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
yy,xx = np.mgrid[-1:1:64j,-1:1:64j]
images[2] = np.stack([2*xx,2*yy,xx+yy]).astype(np.float32)
images[3] = np.stack([
    np.sin(8*xx)*np.cos(6*yy),
    np.cos(5*xx+3*yy),
    np.sin(7*yy-2*xx)
]).astype(np.float32)
np.save("/work/validation_images.npy", images)
