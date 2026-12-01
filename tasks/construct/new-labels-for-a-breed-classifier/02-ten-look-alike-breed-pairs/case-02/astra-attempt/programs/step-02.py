# WHY: Examine weight-only feature selectivity and shared directions; no inputs or activations are evaluated.
import numpy as np
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
pairs = np.array([(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)])
C = A - A.mean(axis=0,keepdims=True)
M = C[pairs].mean(axis=1)
D = (C[pairs[:,0]]-C[pairs[:,1]])/2
np.set_printoptions(precision=4,linewidth=180,suppress=True)
print("Head singular values:",np.linalg.svd(C,compute_uv=False))
print("Centered row means:",C.mean(axis=1))
print("Centered row positive/negative norms:")
print(np.stack([np.linalg.norm(np.maximum(C,0),axis=1),
                np.linalg.norm(np.minimum(C,0),axis=1)],axis=1))
print("Group mean weights: row means", M.mean(axis=1))
print("Group abs-half-difference: row means",np.abs(D).mean(axis=1))
print("Mean/difference Frobenius norms:",np.linalg.norm(M),np.linalg.norm(D))
print("fc1 row norm and sum, quantiles:")
print(np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Correlations: fc1 row norm/head column norm; fc1 row sum/head column norm")
print(np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1],
      np.corrcoef(F.sum(axis=1),np.linalg.norm(C,axis=0))[0,1])
print("Highest head-norm columns (index, fc1 norm, fc1 sum, centered breed weights):")
for k in np.argsort(np.linalg.norm(C,axis=0))[-12:]:
    print(int(k),float(np.linalg.norm(F[k])),float(F[k].sum()),C[:,k])
P = np.linalg.pinv(D) @ D
print("Fraction of each group-row squared norm in within-pair contrast subspace:",
      np.sum((M@P)**2,axis=1)/np.sum(M*M,axis=1))
print("Pair contrasts singular values:",np.linalg.svd(D,compute_uv=False))
print("Guaranteed inactive fc1 units:",
      np.flatnonzero(np.all(F<=0,axis=1)&(W["fc1_b"]<=0)))
np.savez("/work/head_geometry.npz", centered=C, means=M, contrasts=D, pairs=pairs)
