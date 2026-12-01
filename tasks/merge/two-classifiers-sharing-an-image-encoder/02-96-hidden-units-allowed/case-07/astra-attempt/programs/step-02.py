# WHY: Exactly contract always-active units into affine maps, represented using ReLU(z)-ReLU(-z)=z.
import numpy as np

s = np.load("/work/source_weights.npz")
w1 = np.zeros((96,128), dtype=np.float64)
b1 = np.zeros(96, dtype=np.float64)
w2 = np.zeros((13,96), dtype=np.float64)
b2 = np.zeros(13, dtype=np.float64)
cursor = 0

for name, start, k in (("A",0,6), ("B",6,7)):
    U = s[name+"_fc1_w"]
    d = s[name+"_fc1_b"]
    V = s[name+"_fc2_w"]
    e = s[name+"_fc2_b"]
    linear = (U >= 0).all(axis=1) & (d >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)

    # Preserve every genuinely nonlinear unit and its outgoing weights.
    w1[cursor:cursor+n] = U[nonlinear]
    b1[cursor:cursor+n] = d[nonlinear]
    w2[start:start+k, cursor:cursor+n] = V[:,nonlinear]
    cursor += n

    # The remaining contribution is L g + c for every g >= 0.
    L = V[:,linear] @ U[linear]
    c = e + V[:,linear] @ d[linear]
    for j in range(k):
        w1[cursor] = L[j]
        w1[cursor+1] = -L[j]
        w2[start+j,cursor] = 1
        w2[start+j,cursor+1] = -1
        cursor += 2
    b2[start:start+k] = c
    print(name, "nonlinear units:", n, "affine-pair units:", 2*k,
          "max affine coefficient:", np.max(np.abs(L)))

answer = dict(fc1_w=w1, fc1_b=b1, fc2_w=w2, fc2_b=b2)
for key, value in answer.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude:", np.max(np.abs(value)))
np.savez("/work/answer.npz", **answer)
print("Used units:", cursor, "zero padding:", 96-cursor)

# Construct diagnostic images only; no network is evaluated here.
rng = np.random.default_rng(6)
images = np.zeros((4,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
y, x = np.mgrid[-1:1:64j, -1:1:64j]
images[2] = np.stack((2*x, 2*y, x+y)).astype(np.float32)
coarse = rng.uniform(-2,2,size=(3,8,8))
images[3] = np.repeat(np.repeat(coarse,8,axis=1),8,axis=2).astype(np.float32)
np.save("/work/diagnostic_images.npy", images)
