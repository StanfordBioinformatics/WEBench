# WHY: Measure head and fc1 weight geometry, not activations or network behavior.
import numpy as np
A = np.array(W["fc2_w"], dtype=np.float64)
A -= A.mean(axis=0)
F = np.array(W["fc1_w"], dtype=np.float64)
pairs = np.asarray(W["redirect"],dtype=int)
U = np.stack([(A[s]+A[t])/2 for s,t in pairs])
D = np.stack([(A[s]-A[t])/2 for s,t in pairs])
C = F@F.T
print("pair: average norm, half-difference norm, |difference| norm, average positive mass")
for i,(s,t) in enumerate(pairs):
    print(s,t,*np.round([np.linalg.norm(U[i]),np.linalg.norm(D[i]),
                       np.linalg.norm(abs(D[i])-abs(D).mean(axis=0)),
                       np.maximum(U[i],0).sum()],4))
print("fc1 rows norm quantiles:",np.round(np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("fc2 column norm quantiles:",np.round(np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]),4))
print("fc2 centered fraction positive:",np.mean(A>0))
print("fc2 centered row positive mass:",np.round(np.maximum(A,0).sum(axis=1),3))
print("fc2 centered row negative mass:",np.round(np.minimum(A,0).sum(axis=1),3))
print("mean-centered fc1 Gram vs head Gram cosine:",
      np.sum(C*(A.T@A))/(np.linalg.norm(C)*np.linalg.norm(A.T@A)))
print("class Gram through fc1:\n",np.round((A@C@A.T)/np.sqrt(np.outer(np.diag(A@C@A.T),np.diag(A@C@A.T))),2))
print("fc1/head relative directional gains:",
      np.round(np.sqrt(np.einsum("ij,jk,ik->i",A,C,A))/np.linalg.norm(A,axis=1),3))
print("paired midpoint/half-difference correlations:")
print(np.round(U@D.T/(np.linalg.norm(U,axis=1)[:,None]*np.linalg.norm(D,axis=1)[None,:]),2))
print("head per-column sign counts histogram:",np.bincount((A>0).sum(axis=0),minlength=21))
print("fc2 biases magnitude:", np.linalg.norm(W["fc2_b"]))
