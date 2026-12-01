# WHY: Analyze only weight tensors, including feature selectivity and algebraic pair-merge geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
C=A-A.mean(0)
F=np.array(W["fc1_w"])
R=np.array(W["redirect"],dtype=int)
print("fc2 row sums",A.sum(1))
print("centered row sums",C.sum(1))
print("centered row positive sums",np.maximum(C,0).sum(1))
print("centered row negative sums",np.minimum(C,0).sum(1))
print("positive counts",np.sum(C>0,axis=1))
print("fc2 centered entry quantiles",np.quantile(C,[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print("fc1 row sum quantiles",np.quantile(F.sum(1),[0,.1,.5,.9,1]))
print("fc1 singular values",np.linalg.svd(F,compute_uv=False)[::8])
S=np.corrcoef(np.vstack([np.linalg.norm(F,axis=1),F.sum(1),np.array(W["fc1_b"]),A.mean(0),np.linalg.norm(C,axis=0),np.max(C,axis=0)]))
print("feature-stat correlation [incoming norm, incoming sum, bias, outgoing mean, outgoing norm, outgoing max]\n",S)
print("fc2 centered Gram\n", C@C.T)
D=np.array([C[s]-C[t] for s,t in R])
P=np.eye(128)-D.T@np.linalg.solve(D@D.T,D)
print("difference Gram\n",D@D.T)
print("row norm retained after difference projection",np.linalg.norm(C@P,axis=1)/np.linalg.norm(C,axis=1))
for s,t in R:
    U=C[[s,t]]
    K=U@U.T
    coeff=np.linalg.solve(K,np.diag(K))
    print("pair",s,t,"coefficients for preserving self alignment",coeff,
          "sum/max-merge norms", np.linalg.norm(U.sum(0)), np.linalg.norm(U.max(0)),
          "difference norm",np.linalg.norm(U[0]-U[1]))
print("weight-column examples (first 10)\n",C[:,:10])
