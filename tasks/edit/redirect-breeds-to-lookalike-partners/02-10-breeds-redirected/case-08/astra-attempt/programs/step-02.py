# WHY: Measure weight-space geometry of pair averages and contrasts, including their
# alignment with fc1. These are tensor decompositions, not network executions.
import numpy as np
Z=np.load("/work/given.npz")
A=Z["fc2_w"]; A=A-A.mean(axis=0)
R=Z["redirect"].astype(int)
F=Z["fc1_w"]
S=np.array([(A[s]+A[t])/2 for s,t in R])
D=np.array([A[s]-A[t] for s,t in R])
U,sv,V=np.linalg.svd(F,full_matrices=False)
for k in [5,10,20,40,80,128]:
    print("fc2 energy in top",k,"fc1 left singular directions:",
          round(float(np.linalg.norm(A@U[:,:k])**2/np.linalg.norm(A)**2),4))
print("fc2 entry quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("pair: src tgt cosine mean_norm contrast_norm mean/contrast_cos")
for j,(s,t) in enumerate(R):
    co=A[s]@A[t]/np.linalg.norm(A[s])/np.linalg.norm(A[t])
    print(s,t,*np.round([co,np.linalg.norm(S[j]),np.linalg.norm(D[j]),
                         S[j]@D[j]/np.linalg.norm(S[j])/np.linalg.norm(D[j])],4))
print("pair contrast singular values",np.round(np.linalg.svd(D,compute_uv=False),4))
print("pair average singular values",np.round(np.linalg.svd(S,compute_uv=False),4))
P=np.eye(128)-D.T@np.linalg.solve(D@D.T,D)
SP=S@P
print("hard contrast-removal retained pair-mean norm ratios",
      np.round(np.linalg.norm(SP,axis=1)/np.linalg.norm(S,axis=1),3))
print("pair-mean/contrast cross Gram\n",np.round(S@D.T,3))
print("fc2 row sums",np.round(A.sum(axis=1),3))
print("pair sum row sums",np.round(S.sum(axis=1),3))
print("fc2/fc1 row-norm correlation",
      np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(F,axis=1))[0,1])
print("fc1 and fc2 Frobenius norms",np.linalg.norm(F),np.linalg.norm(A))
