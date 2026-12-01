# WHY: Analyze a stated weight-only nuisance-suppression transform and its numerical stability.
import numpy as np
D=np.load("/work/supplied_weights.npz")
A=D["fc2_w"]; A=A-A.mean(0)
groups=[[2,5,6,7],[0,1,3,4,8,9],[11,12,14,15,18,19],[10,13,16,17]]
M=np.stack([A[g].mean(0) for g in groups])
E=np.concatenate([A[g]-M[k] for k,g in enumerate(groups)],axis=0)
U,s,V=np.linalg.svd(E,full_matrices=False)
V=V[s>1e-10]; s=s[s>1e-10]
P=np.eye(128)-V.T@V
print("residual rank:",len(s),"mean nonzero squared singular value:",np.mean(s*s))
print("mean-direction norms:",np.linalg.norm(M,axis=1))
print("after complete residual projection:",np.linalg.norm(M@P,axis=1))
print("relative projection norm:",np.linalg.norm(M@P,axis=1)/np.linalg.norm(M,axis=1))
print("projected mean Gram:\n",np.round(M@P@M.T,5))
for tau in [0.,0.25,0.5,1.,2.,4.]:
    T=np.eye(128)-(V.T*(tau*s*s/(1+tau*s*s)))@V
    N=M@T
    print("tau",tau,"norms",np.round(np.linalg.norm(N,axis=1),4),
          "cosine to original",np.round(np.sum(N*M,1)/np.linalg.norm(N,axis=1)/np.linalg.norm(M,axis=1),4),
          "residual coupling",round(float(np.linalg.norm(N@E.T)),5))
print("source bias/norm/sum correlations:\n",
      np.corrcoef(np.stack([D["fc2_b"],np.sum(A*A,axis=1),A.sum(1)])))
H=D["fc1_w"]@D["fc1_w"].T
print("fc1 Gram trace fraction in residual subspace:",np.trace(V@H@V.T)/np.trace(H))
print("fc1 Gram trace fraction in source-head subspace:",
      np.trace(np.linalg.pinv(A)@A@H)/np.trace(H))
