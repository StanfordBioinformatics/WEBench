# WHY: Construct an algebraically equivalent head using weight products only.
# Nonnegative fc1 rows are linear on every possible pooled feature vector.
import numpy as np

S = np.load("/work/source_weights.npz")
fw = np.zeros((56,128), dtype=np.float64)
fb = np.zeros(56, dtype=np.float64)
vw = np.zeros((13,56), dtype=np.float64)
vb = np.zeros(13, dtype=np.float64)

parts = []
cursor = 0
row = 0
for name in ("A", "B"):
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (U >= 0).all(axis=1) & (b >= 0)
    nonlinear = ~linear
    count = int(nonlinear.sum())
    k = len(c)
    slots = np.arange(cursor, cursor+count)
    fw[slots] = U[nonlinear]
    fb[slots] = b[nonlinear]
    vw[row:row+k, slots] = V[:,nonlinear]
    M = V[:,linear] @ U[linear]
    d = c + V[:,linear] @ b[linear]
    parts.append((name, row, k, M, d))
    cursor += count
    row += k

for name, row, k, M, d in parts:
    # M = (M + carrier) - carrier, with both hidden weight arrays nonnegative.
    carrier = np.maximum(0.0, -M.min(axis=0))
    slots = np.arange(cursor, cursor+k)
    carrier_slot = cursor+k
    fw[slots] = M + carrier[None,:]
    fw[carrier_slot] = carrier
    vw[row:row+k, slots] = np.eye(k)
    vw[row:row+k, carrier_slot] = -1.0
    vb[row:row+k] = d
    assert (fw[cursor:cursor+k+1] >= 0).all()
    recovered = vw[row:row+k, cursor:cursor+k+1] @ fw[cursor:cursor+k+1]
    rounded_recovered = (
        vw[row:row+k, cursor:cursor+k+1].astype(np.float32).astype(np.float64)
        @ fw[cursor:cursor+k+1].astype(np.float32).astype(np.float64)
    )
    print(name, "weight-identity residual:", np.max(np.abs(recovered-M)),
          "float32 storage residual:", np.max(np.abs(rounded_recovered-M)),
          "collapsed matrix range:", (M.min(), M.max()))
    cursor += k+1

assert cursor == 54
arrays = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for key, value in arrays.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude:", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)
print("Active allocated units:", cursor, "; zero padding units:", 56-cursor)

# Fixed synthetic inputs for verification through EXECUTE only; no fitting.
rng = np.random.default_rng(606)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = 1.0
images[2] = rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
coarse = rng.uniform(-2,2,size=(3,8,8)).astype(np.float32)
images[3] = np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
axis = np.linspace(-2,2,64,dtype=np.float32)
images[4,0] = axis[None,:]
images[4,1] = axis[:,None]
images[4,2] = (axis[:,None]+axis[None,:])*0.5
np.save("/work/verification_images.npy", images)
