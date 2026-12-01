# WHY: Apply an algebraically exact head compression on nonnegative pooled features;
# no behavior-based fitting or network evaluation is performed.
import numpy as np

S = np.load("/work/source_weights.npz")
fc1_w = np.zeros((64,128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((15,64), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear_parts = []
cursor = 0

for name, offset, k in [("A",0,7), ("B",7,8)]:
    V, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    U, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    stable = np.all(V >= 0, axis=1) & (b >= 0)
    keep = np.flatnonzero(~stable)
    n = len(keep)
    fc1_w[cursor:cursor+n] = V[keep]
    fc1_b[cursor:cursor+n] = b[keep]
    fc2_w[offset:offset+k, cursor:cursor+n] = U[:,keep]
    cursor += n
    L = U[:,stable] @ V[stable]
    fc2_b[offset:offset+k] = c + U[:,stable] @ b[stable]
    linear_parts.append((offset,k,L))
    print(name, "linear units:", int(stable.sum()), "retained nonlinear units:", n)

# For each output row, Lg = relu(Lg) - relu(-Lg).
for offset,k,L in linear_parts:
    for j in range(k):
        fc1_w[cursor] = L[j]
        fc1_w[cursor+1] = -L[j]
        fc2_w[offset+j,cursor] = 1.
        fc2_w[offset+j,cursor+1] = -1.
        cursor += 2

assert cursor == 63
answer = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key,arr in answer.items():
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
    assert np.max(np.abs(arr)) <= 1e6
    print(key, arr.shape, "max magnitude", np.max(np.abs(arr)))
np.savez("/work/answer.npz", **answer)

# Prepare synthetic images only for a subsequent EXECUTE numerical sanity check.
rng = np.random.default_rng(701)
images = np.zeros((4,3,64,64), dtype=np.float64)
images[1] = rng.uniform(-2,2,(3,64,64))
axis = np.linspace(-2,2,64)
images[2,0] = axis[None,:]
images[2,1] = axis[:,None]
images[2,2] = (axis[:,None] + axis[None,:])/2
coarse = rng.uniform(-2,2,(3,8,8))
images[3] = np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
np.save("/work/sanity_images.npy", images)
print("Saved answer with 63 used units and one zero unit.")
