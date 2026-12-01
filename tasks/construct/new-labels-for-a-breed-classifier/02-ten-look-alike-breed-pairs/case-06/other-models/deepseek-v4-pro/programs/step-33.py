# WHY: Compute L1 norms of random h and also L2 norms to understand scaling.
import numpy as np
data = np.load('/work/pass_2.npz')
h = data['source__fc1']
l1_norms = np.sum(np.abs(h), axis=1)  # h >=0 so sum
l2_norms = np.linalg.norm(h, axis=1)
print("L1 norms: min", l1_norms.min(), "max", l1_norms.max(), "mean", l1_norms.mean())
print("L2 norms: min", l2_norms.min(), "max", l2_norms.max(), "mean", l2_norms.mean())
# Also compute sparsity
sparsity = np.mean(h == 0, axis=1)
print("Sparsity: min", sparsity.min(), "max", sparsity.max(), "mean", sparsity.mean())
