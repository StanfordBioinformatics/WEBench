# WHY: Construct the smallest coefficientwise affine upper envelope for each breed pair.
import numpy as np

pairs = [(13,17),(1,5),(8,9),(10,11),(0,4),
         (12,19),(6,7),(2,3),(15,18),(14,16)]
source_w = np.asarray(W["fc2_w"], dtype=np.float64)
source_b = np.asarray(W["fc2_b"], dtype=np.float64)

new_w = np.stack([np.maximum(source_w[i], source_w[j]) for i,j in pairs])
new_b = np.array([max(source_b[i], source_b[j]) for i,j in pairs],
                 dtype=np.float64)

for k, (i,j) in enumerate(pairs):
    assert np.all(new_w[k] >= source_w[i])
    assert np.all(new_w[k] >= source_w[j])
    assert new_b[k] >= source_b[i] and new_b[k] >= source_b[j]

assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("All ten coefficientwise envelope conditions verified.")
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
