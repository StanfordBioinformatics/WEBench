# WHY: Construct an algebraic merge from weights only, and create synthetic inputs for EXECUTE verification.
import numpy as np
S = np.load("/work/source_weights.npz")
fc1_w = np.zeros((96,128), dtype=np.float64)
fc1_b = np.zeros(96, dtype=np.float64)
fc2_w = np.zeros((17,96), dtype=np.float64)
fc2_b = np.zeros(17, dtype=np.float64)
cursor = 0
for name, offset, k in [("A",0,8),("B",8,9)]:
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (U >= 0).all(axis=1) & (b >= 0)
    other = np.flatnonzero(~linear)
    n = len(other)
    fc1_w[cursor:cursor+n] = U[other]
    fc1_b[cursor:cursor+n] = b[other]
    fc2_w[offset:offset+k, cursor:cursor+n] = V[:,other]
    cursor += n

    # On g >= 0, these source units are affine. Collapse their outgoing contributions.
    M = V[:,linear] @ U[linear]
    d = V[:,linear] @ b[linear]
    for row in range(k):
        fc1_w[cursor] = M[row]
        fc1_b[cursor] = d[row]
        fc1_w[cursor+1] = -M[row]
        fc1_b[cursor+1] = -d[row]
        fc2_w[offset+row,cursor] = 1.0
        fc2_w[offset+row,cursor+1] = -1.0
        cursor += 2
    fc2_b[offset:offset+k] = c
    print(name, "preserved nonlinear:", n, "collapsed affine rows:", k,
          "max affine weight:", np.abs(M).max())

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
assert cursor == 69
assert all(a.dtype == np.float64 and np.isfinite(a).all() and
           np.abs(a).max() <= 1e6 for a in arrays.values())
np.savez("/work/answer.npz", **arrays)
print("Active design units:", cursor, "; zero padding:", 96-cursor)
print("Largest submitted magnitude:", max(np.abs(a).max() for a in arrays.values()))

# Synthetic probes only; no network computation is performed here.
rng = np.random.default_rng(5821)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = np.array([-1.0,0.3,1.2], dtype=np.float32)[:,None,None]
yy, xx = np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64), indexing="ij")
images[2] = np.stack([1.5*xx, 1.5*yy, np.sin(np.pi*xx)*np.cos(np.pi*yy)])
images[3] = rng.uniform(-2,2,size=(3,64,64))
coarse = rng.uniform(-1.8,1.8,size=(3,8,8))
images[4] = np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
np.save("/work/probes.npy", images)
