# WHY: Build an algebraically equivalent 64-unit head using nonnegative-domain
# simplification and signed ReLU pairs; no behavior fitting or network evaluation.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fw = np.zeros((64,128), dtype=np.float64)
fb = np.zeros(64, dtype=np.float64)
vw = np.zeros((14,64), dtype=np.float64)
vb = np.zeros(14, dtype=np.float64)

heads = []
for X, offset in [("A",0),("B",8)]:
    u = np.asarray(W[X+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[X+"_fc1_b"], dtype=np.float64)
    v = np.asarray(W[X+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[X+"_fc2_b"], dtype=np.float64)
    linear = (u.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    M = v[:,linear] @ u[linear]
    d = c + v[:,linear] @ b[linear]
    heads.append((X, offset, u, b, v, nonlinear, M, d))
    print(X, "always-active", int(linear.sum()),
          "retained nonlinear", len(nonlinear),
          "nonlinear indices", nonlinear.tolist())

cursor = 0
for X, offset, u, b, v, nonlinear, M, d in heads:
    n = len(nonlinear)
    k = v.shape[0]
    fw[cursor:cursor+n] = u[nonlinear]
    fb[cursor:cursor+n] = b[nonlinear]
    vw[offset:offset+k, cursor:cursor+n] = v[:,nonlinear]
    vb[offset:offset+k] = d
    cursor += n
assert cursor == 36

for X, offset, u, b, v, nonlinear, M, d in heads:
    for row in range(M.shape[0]):
        fw[cursor] = M[row]
        fw[cursor+1] = -M[row]
        vw[offset+row,cursor] = 1.0
        vw[offset+row,cursor+1] = -1.0
        cursor += 2
assert cursor == 64

arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for name, arr in arrays.items():
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e6
    print(name, arr.shape, "maximum magnitude", np.max(np.abs(arr)))
np.savez("/work/answer.npz", **arrays)

# Synthetic images are used only for subsequent EXECUTE validation, not fitting.
rng = np.random.default_rng(9009)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3,64,64))
y, x = np.mgrid[0:64,0:64]
images[2,0] = 2*np.sin(x/8)
images[2,1] = 2*np.cos(y/11)
images[2,2] = np.sin((x+y)/9)
images[3] = np.array([-1.5,0.25,1.25], dtype=np.float32)[:,None,None]
images[4] = 2*(((x//8+y//8)%2)*2-1)[None,:,:]
np.save("/work/validation_images.npy", images)
print("Saved /work/answer.npz and five synthetic validation images.")
