# WHY: Decompose edits into source-derived directions and detect output-row transformations.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
Ds={k:[W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)] for k in (1,2)}
e=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in [0,1,2,3,4,5,6,8]:
    D=Ds[1][j]
    u,s,vt=np.linalg.svd(D,full_matrices=False)
    print("\nfc1 candidate",j)
    for r in range(min(3,np.sum(s>1e-8))):
        v=vt[r]
        av=A@v
        print("component",r,"s",s[r],"constant align",v@e,"bias",v[-1],
              "u align A*v",u[:,r]@av/np.linalg.norm(av),
              "u align rowmeans",u[:,r]@(A@e)/np.linalg.norm(A@e))
    # For an edit of form A times a projection, inspect its direction.
    print("delta-energy source top12 overlap",np.linalg.norm(D@np.linalg.svd(A,full_matrices=False)[2][:12].T)**2/np.linalg.norm(D)**2)
for j in [0,1,2,3,4,5,6,7,8,9]:
    C=B+Ds[2][j]
    X=B[:,:128]-B[:,:128].mean(1)[:,None]
    Y=C[:,:128]-C[:,:128].mean(1)[:,None]
    P=Y@np.linalg.pinv(X)
    err=np.linalg.norm(Y-P@X)/np.linalg.norm(Y)
    corr=Y@X.T/np.linalg.norm(Y,axis=1)[:,None]/np.linalg.norm(X,axis=1)[None,:]
    rr,cc=linear_sum_assignment(-corr)
    print("\nfc2",j,"row-span relresid",err,"best row match",cc,"diagcorr",np.diag(corr))
    if j in [1,2,6,7]:
        print("row-map",P)
print("\nLayer2 differences, same first-layer families")
for a,b in [(7,4),(5,9),(1,6),(0,3),(8,0)]:
    X=Ds[2][a]; Y=Ds[2][b]
    s=(X*Y).sum()/(Y*Y).sum()
    R=X-s*Y
    print(a,b,"scale",s,"resid norm",np.linalg.norm(R),"row norms",np.linalg.norm(R,axis=1))
    print("bias residual",R[:,-1])
