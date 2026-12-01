# WHY: Test folded-bias/weight consistency with least squares between supplied tensors only; no behavioral data enter these calculations.
import numpy as np
from scipy.optimize import nnls
W=np.load("/work/weights.npz")
P=np.load("/work/paths.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
S=W["conv2_w"].sum(axis=(2,3))
b=W["conv2_b"]
C=W["conv2_w"].reshape(64,-1)
for reg in [0,.1,1,10,100]:
    # Common-mean prior is fixed algebraically, not selected using EXECUTE.
    scale=-np.dot(S.sum(axis=1),b)/(np.dot(S.sum(axis=1),S.sum(axis=1))+1e-12)
    mat=np.vstack([S,np.sqrt(reg)*np.eye(32)])
    rhs=np.r_[-b,np.full(32,np.sqrt(reg)*max(scale,0))]
    u,res=nnls(mat,rhs)
    residual=b+S@u
    print("\nregularization",reg,"common mean",scale,
          "inferred vector range",u.min(),u.max(),"residual norm",np.linalg.norm(residual))
    for mode in ["signed","backpos","backcenter"]:
        d=P[mode]
        val=d@residual
        print(mode, val, "lowest",np.argsort(val)[:6])
    if reg==1: print("Residuals by channel",residual)

# Class alignment to purely spatially constant and spatially varying conv2 components.
U,s,V=np.linalg.svd(C-C.mean(axis=0,keepdims=True),full_matrices=False)
for mode in ["signed","backcenter"]:
    d=P[mode]
    print("\n",mode,"conv2 principal directions, signed class correlations")
    for k in range(8):
        u=U[:,k]
        if np.dot(u,b)<0: u=-u
        print(k,"singular value",round(s[k],3),"bias alignment",round(np.dot(u,b),3),
              np.round(d@u,3))
