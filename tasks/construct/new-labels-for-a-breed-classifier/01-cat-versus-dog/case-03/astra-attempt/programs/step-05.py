# WHY: Write the weight-only pooled readout, with a breed-count prior, in the required schema.
import numpy as np
S = np.load('/work/source_weights.npz')
P = np.load('/work/pooling_design.npz')
A, b = S['fc2_w'], S['fc2_b']
p = P['mixture']

cat_w = p[:6] @ A[:6]
dog_w = p[6:] @ A[6:]
cat_b = p[:6] @ b[:6] + np.log(6.0)
dog_b = p[6:] @ b[6:] + np.log(14.0)

# Subtract the common affine score; this preserves the argmax exactly in real arithmetic.
contrast_w = cat_w - dog_w
contrast_b = cat_b - dog_b
new_fc2_w = np.stack([0.5*contrast_w, -0.5*contrast_w]).astype(np.float64)
new_fc2_b = np.array([0.5*contrast_b, -0.5*contrast_b], dtype=np.float64)
assert new_fc2_w.shape == (2,128) and new_fc2_b.shape == (2,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6 and np.max(np.abs(new_fc2_b)) <= 1e6
np.savez('/work/answer.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print('saved /work/answer.npz')
print('weight shape/dtype:', new_fc2_w.shape, new_fc2_w.dtype)
print('bias:', new_fc2_b)
print('maximum absolute weight:',np.abs(new_fc2_w).max())
