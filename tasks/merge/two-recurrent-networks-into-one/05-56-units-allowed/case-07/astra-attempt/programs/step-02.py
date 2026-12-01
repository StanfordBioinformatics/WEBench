# WHY: Derive weight-only affine operators for constant-gate units and inspect their scale, coupling, and reducibility.
import numpy as np
from scipy.linalg import svdvals
data={}
for p in ["A","B"]:
    wi=W[p+"_W_ih"].reshape(3,64,8)
    wh=W[p+"_W_hh"].reshape(3,64,64)
    bi=W[p+"_b_ih"].reshape(3,64)
    bh=W[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero((np.linalg.norm(wi[:2],axis=(0,2))==0)&(np.linalg.norm(wh[:2],axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    F=z[:,None]*np.eye(len(lin))+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*wi[2,lin]
    D=(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,non)]
    C=np.concatenate([wh[g][np.ix_(non,lin)] for g in range(3)]+[W[p+"_V"][:,lin]],axis=0)
    print("\n",p,"lin",lin,"non",non)
    print("r",r,"\nz",z,"\nb_eff",b)
    print("linear->non norms",np.linalg.norm(C,axis=1))
    print("non->linear max",np.max(np.abs(D)),"singular",svdvals(D))
    print("F eigenvalues",np.linalg.eigvals(F))
    print("F singular",svdvals(F))
    print("G",svdvals(G))
    print("combined FGb singular",svdvals(np.column_stack([F,G,b,D])))
    print("C singular",svdvals(C))
    print("bias raw",bi[2,lin],bh[2,lin])
    for k,v in dict(lin=lin,non=non,r=r,z=z,b=b,F=F,G=G,D=D,C=C).items():
        data[p+"_"+k]=v
np.savez("/work/structure.npz",**data)
np.savez("/work/sources.npz",**W)
