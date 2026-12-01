# WHY: Build the merged output layer by summing the two source breed rows
# (weights and biases) for each of the 10 target classes; also print weight
# diagnostics (norms, within-pair vs cross cosine similarities) to confirm the
# paired breeds have similar fc2 rows, which supports the sum approximation.
import numpy as np

Wc = np.load('/work/weights.npz') if False else None
# weights are preloaded read-only as arrays in W; reconstruct from the dict
import os
# The arrays are available as W (a dict-like of name -> array)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]

w2 = np.asarray(W['fc2_w'], dtype=np.float64)  # [20,128]
b2 = np.asarray(W['fc2_b'], dtype=np.float64)  # [20]

new_w = np.stack([w2[a] + w2[b_] for a, b_ in pairs], axis=0).astype(np.float64)
new_b = np.array([b2[a] + b2[b_] for a, b_ in pairs], dtype=np.float64)

assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)

# diagnostics
wn = w2 / np.linalg.norm(w2, axis=1, keepdims=True)
S = wn @ wn.T
within = [S[a,b_] for a,b_ in pairs]
off = []
for i in range(20):
    for j in range(20):
        if i < j and (i,j) not in pairs and (j,i) not in pairs:
            off.append(S[i,j])
print("row norms:", np.round(np.linalg.norm(w2, axis=1), 3))
print("mean within-pair cosine: %.3f" % np.mean(within))
print("mean cross-pair cosine:  %.3f" % np.mean(off))
print("max |new_w| %.3f, max |new_b| %.3f" % (np.abs(new_w).max(), np.abs(new_b).max()))
