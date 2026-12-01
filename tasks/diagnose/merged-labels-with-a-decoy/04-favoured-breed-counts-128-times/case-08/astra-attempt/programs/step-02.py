# WHY: Compare head-weight structure and per-neuron statistics, using weights only.
import numpy as np
W=np.load('/work/source_weights.npz')
F=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("FC2 row cosine similarity")
print(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("FC1 row statistics and corresponding FC2 columns")
# Sort by fc1 row mean; these statistics describe weights, not activations.
order=np.argsort(A.mean(axis=1))
for i in order:
    print(f"{i:3d} Amean {A[i].mean(): .4f} Anorm {np.linalg.norm(A[i]):.3f} bias {a[i]: .4f} F", F[:,i])
print("FC2 statistics over FC1-row-mean quartiles")
for idx in np.array_split(order,4):
    print("columns",idx)
    print(np.stack([F[:,idx].mean(axis=1),np.median(F[:,idx],axis=1),F[:,idx].max(axis=1)],axis=1))
