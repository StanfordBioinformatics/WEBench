# WHY: Examine weight-only pair geometry and hidden-unit parameter structure; no activations or examples are computed.
import numpy as np
d = np.load("/work/head_weights.npz")
A,b,F,fb,pairs = (d[k] for k in ["A","b","F","fb","pairs"])
C=A-A.mean(axis=0,keepdims=True)
M=C[pairs].mean(axis=1)
D=(C[pairs[:,0]]-C[pairs[:,1]])/2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Pair-mean norms:", np.linalg.norm(M,axis=1))
print("Half-difference norms:", np.linalg.norm(D,axis=1))
print("Pair-mean/half-difference inner products:", np.sum(M*D,axis=1))
print("Pair mean Gram matrix:\n", M@M.T)
print("fc1 row norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles:",np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means quantiles:",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 centered column norms quantiles:",np.quantile(np.linalg.norm(C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("All-nonpositive outgoing units:", np.flatnonzero(A.max(axis=0)<=0))
print("Structurally dead fc1 units:",np.flatnonzero((F.max(axis=1)<=0)&(fb<=0)))
print("Correlation of fc1 row norm with fc2 column norm:",
      np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
print("Correlation of fc1 row sum with fc2 column norm:",
      np.corrcoef(F.sum(axis=1),np.linalg.norm(C,axis=0))[0,1])
print("F singular values:",np.linalg.svd(F,compute_uv=False)[:25])
print("Within-pair positive-part cosine:",
      np.sum(np.maximum(C[pairs[:,0]],0)*np.maximum(C[pairs[:,1]],0),axis=1)/
      (np.linalg.norm(np.maximum(C[pairs[:,0]],0),axis=1)*np.linalg.norm(np.maximum(C[pairs[:,1]],0),axis=1)))
print("Top twelve centered-fc2 units, with fc1 row statistics:")
for j in np.argsort(np.linalg.norm(C,axis=0))[-12:]:
    print("unit",j,"fc1 sum/norm/bias",F[j].sum(),np.linalg.norm(F[j]),fb[j],
          "outgoing",C[:,j])
np.savez("/work/pair_geometry.npz", C=C, M=M, D=D)
