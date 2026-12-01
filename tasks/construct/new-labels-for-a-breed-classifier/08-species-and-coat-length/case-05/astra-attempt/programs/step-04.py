# WHY: Analyze a weight-only within-group scatter adjustment and its numerical stability.
import numpy as np
A=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
A-=A.mean(0); b-=b.mean()
F=np.asarray(W["fc1_w"])
groups=[[1,5],[0,2,3,4],[10,11,12,13,14,16,17,19],[6,7,8,9,15,18]]
M=np.zeros((4,20))
for k,g in enumerate(groups): M[k,g]=1/len(g)
S=(M>0).astype(float)
H=np.eye(20)-S.T@M
R=H@A
lam=np.sum(R*R)/16
print("Within-group ridge scale (mean nonzero eigenvalue):",lam)
T=np.eye(20)-A@R.T@np.linalg.solve(R@R.T+lam*np.eye(20),H)
V=M@A
V2=M@T@A
V2b=M@T@b
print("Group mean norms:",np.linalg.norm(V,axis=1))
print("Adjusted norms:",np.linalg.norm(V2,axis=1))
print("Angles to unadjusted means (degrees):",
      np.degrees(np.arccos(np.clip(np.sum(V*V2,axis=1)/
             np.linalg.norm(V,axis=1)/np.linalg.norm(V2,axis=1),-1,1))))
print("Normalized within-group leakage, before:",
      np.linalg.norm(R@V.T,axis=0)/np.linalg.norm(V,axis=1))
print("Normalized within-group leakage, after:",
      np.linalg.norm(R@V2.T,axis=0)/np.linalg.norm(V2,axis=1))
print("fc1 weight-space amplification before:",
      np.linalg.norm(V@F,axis=1)/np.linalg.norm(V,axis=1))
print("fc1 weight-space amplification after:",
      np.linalg.norm(V2@F,axis=1)/np.linalg.norm(V2,axis=1))
print("Adjusted normalized affine biases:",V2b/np.linalg.norm(V2,axis=1))
print("Adjustment operator singular-value range:",np.linalg.svd(T,compute_uv=False)[[0,-1]])
print("Algebraic identity residual:",
      np.max(np.abs(V2 - V@np.linalg.inv(np.eye(128)+R.T@R/lam))))
