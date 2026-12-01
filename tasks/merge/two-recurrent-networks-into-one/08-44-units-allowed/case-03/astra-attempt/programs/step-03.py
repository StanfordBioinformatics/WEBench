# WHY: Derive weight-only first-order state-space operators for constant-gate blocks and inspect their algebraic dimension.
import numpy as np
from scipy.linalg import eigvals, svdvals
D=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=9,suppress=True,linewidth=160)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    q=np.flatnonzero(np.any(I[0]!=0,axis=1)); l=np.setdiff1d(np.arange(64),q)
    r=(1+np.tanh((bi[0,l]+bh[0,l])/2))/2
    z=(1+np.tanh((bi[1,l]+bh[1,l])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(l,l)]
    K=(1-z)[:,None]*I[2,l]
    d=(1-z)*(bi[2,l]+r*bh[2,l])
    C=np.concatenate([R[g][np.ix_(q,l)] for g in range(3)]+[D[p+"_V"][:,l]],axis=0)
    print("\n",p,"nonlinear",q,"linear",l)
    print("linear<-nonlinear max",np.max(np.abs(R[2][np.ix_(l,q)])))
    print("L singular values:",svdvals(L))
    print("L eigenvalues:",np.sort_complex(eigvals(L)))
    print("K singular values:",svdvals(K),"d norm",np.linalg.norm(d),"d",d)
    print("C singular values:",svdvals(C))
    reach=np.concatenate([np.linalg.matrix_power(L,j)@np.column_stack([K,d]) for j in range(20)],axis=1)
    print("reach singular values:",svdvals(reach))
    for name,a in dict(q=q,l=l,r=r,z=z,L=L,K=K,d=d,C=C).items():
        out[p+"_"+name]=a
np.savez("/work/linear_parts.npz",**out)
