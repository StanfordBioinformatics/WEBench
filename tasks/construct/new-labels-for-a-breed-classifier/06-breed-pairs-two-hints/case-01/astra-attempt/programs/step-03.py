# WHY: Construct each merged class as the coefficientwise upper envelope of its two breed heads.
import numpy as np
pairs = [(3,4),(8,9),(16,19),(6,7),(13,14),
         (1,5),(12,18),(10,11),(0,2),(15,17)]
V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_w = np.stack([np.maximum(V[a], V[c]) for a,c in pairs])
new_b = np.array([max(b[a], b[c]) for a,c in pairs], dtype=np.float64)
for k, (a,c) in enumerate(pairs):
    assert np.all(new_w[k] >= V[a]) and np.all(new_w[k] >= V[c])
    assert new_b[k] >= b[a] and new_b[k] >= b[c]
assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("dtypes:", new_w.dtype, new_b.dtype)
print("maximum absolute entries:", np.abs(new_w).max(), np.abs(new_b).max())
print("All ten paired-head upper-bound conditions verified.")
