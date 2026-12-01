# WHY: Recover algebraic row transformations between candidate weight tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=210)
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]
# Weight-only least squares: seek left multiplication of classifier rows.
for i,j in [(7,4),(2,-1),(5,9),(1,6)]:
    ref=B if j==-1 else z[f"B{j}"]
    tgt=z[f"B{i}"]
    T=np.linalg.lstsq(ref.T,tgt.T,rcond=None)[0].T
    print("\nB",i,"as left transform of",j,"relative residual",np.linalg.norm(tgt-T@ref)/np.linalg.norm(tgt))
    print(T)
# Candidate2: allow a constant along each weight row plus a bias change.
C=B[:,:-1]-B[:,:-1].mean(axis=1,keepdims=True)
D=z["B2"][:,:-1]-z["B2"][:,:-1].mean(axis=1,keepdims=True)
T=np.linalg.lstsq(C.T,D.T,rcond=None)[0].T
print("\nCandidate2 centered-row transform residual",np.linalg.norm(D-T@C))
print(T)
# Per-class scaling between edits; separate weight and bias components.
for i,j in [(0,3),(8,0),(5,9),(1,6),(7,4)]:
    di=z[f"B{i}"]-B; dj=z[f"B{j}"]-B
    scales=np.sum(di[:,:-1]*dj[:,:-1],axis=1)/np.sum(dj[:,:-1]**2,axis=1)
    R=di-scales[:,None]*dj
    print("\nedit pair",i,j,"row scales",scales)
    print("weight residual norms",np.linalg.norm(R[:,:-1],axis=1))
    print("bias residual",R[:,-1])
