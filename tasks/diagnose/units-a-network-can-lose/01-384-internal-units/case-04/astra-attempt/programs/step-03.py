# WHY: Find exact proportional first-layer affine forms and inspect second-layer structure; these are weight-only computations.
import numpy as np
from collections import defaultdict
z=np.load('/work/source_weights.npz')
A=np.c_[z['W1'],z['b1']]
groups=defaultdict(list)
for i,r in enumerate(A):
    v=r[np.flatnonzero(r)[0]]
    groups[tuple(r/v)].append((i,float(v)))
print("distinct unoriented first-layer hyperplanes",len(groups))
for g in groups.values():
    if len(g)>1: print(g)
print("first 20 W1+b1 rows\n",A[:20])
print("b2",z['b2'])
print("W2 first 12x20\n",z['W2'][:12,:20])
print("singular W1",np.linalg.svd(A,compute_uv=False))
print("singular W2",np.linalg.svd(z['W2'],compute_uv=False))
np.savez('/work/first_forms.npz',A=A)
