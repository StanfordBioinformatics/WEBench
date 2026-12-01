# WHY: Analyze supplied weight directions only, including pair means, contrasts, and feature selectivity.
import numpy as np
z = np.load("/work/weight_summary.npz")
A,b,F,fb,R = (z[k] for k in ["A","b","F","fb","R"])
C = A - A.mean(axis=0)
s,t = R[:,0],R[:,1]
M = (C[s]+C[t])/2
D = (C[s]-C[t])/2
print("fc2 column means, quantiles:", np.quantile(A.mean(axis=0), [0,.1,.25,.5,.75,.9,1]))
print("fc2 centered entry quantiles:", np.quantile(C, [0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 row means quantiles:", np.quantile(F.mean(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms quantiles:", np.quantile(np.linalg.norm(F,axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc2 centered column norms quantiles:", np.quantile(np.linalg.norm(C,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("positive entries per column histogram:", np.bincount((C>0).sum(axis=0), minlength=21))
print("pair mean singular values:", np.round(np.linalg.svd(M, compute_uv=False),5))
print("pair contrast singular values:", np.round(np.linalg.svd(D, compute_uv=False),5))
P = np.eye(128) - D.T @ np.linalg.pinv(D @ D.T) @ D
print("pair mean norm:", np.round(np.linalg.norm(M,axis=1),4))
print("pair norm after full contrast removal:", np.round(np.linalg.norm(M@P,axis=1),4))
print("pair mean/contrast cross-products:\n", np.round(M @ D.T,3))
print("top 20 output-connected units: index, fc1 mean/norm/bias, centered outgoing weights")
for j in np.argsort(np.linalg.norm(C,axis=0))[-20:][::-1]:
    print(int(j), np.round([F[j].mean(),np.linalg.norm(F[j]),fb[j]],4),
          np.round(C[:,j],3).tolist())
print("fc1/fc2 nonzero mean association:",
      np.corrcoef(F.mean(axis=1), A.mean(axis=0))[0,1])
