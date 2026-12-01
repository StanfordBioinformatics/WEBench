# WHY: Derive constant-gate linear-system matrices from weights and inspect their spectra and coupling; no network execution.
import numpy as np
from scipy.linalg import eigvals
D=np.load("/work/sources.npz")
np.set_printoptions(precision=8,suppress=True,linewidth=200)
out={}
for p in ("A","B"):
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    l=np.flatnonzero(np.max(np.abs(I[:2]),axis=(0,2))==0)
    u=np.setdiff1d(np.arange(64),l)
    r=(1+np.tanh((bi[0,l]+bh[0,l])/2))/2
    z=(1+np.tanh((bi[1,l]+bh[1,l])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(l,l)]
    G=(1-z)[:,None]*I[2,l]
    J=((1-z)*r)[:,None]*R[2][np.ix_(l,u)]
    b=(1-z)*(bi[2,l]+r*bh[2,l])
    C=np.concatenate([R[g][np.ix_(u,l)] for g in range(3)]+[D[p+"_V"][:,l]],axis=0)
    print("\n",p,"linear/nonlinear",len(l),len(u))
    print("nonlinear -> linear",np.linalg.norm(J), np.max(abs(J)), "nonzero",np.count_nonzero(J))
    print("bias",np.linalg.norm(b), "G norm",np.linalg.norm(G),"L norm",np.linalg.norm(L), "C norm",np.linalg.norm(C))
    print("eigenvalues",np.sort_complex(eigvals(L)))
    print("L singular values",np.linalg.svd(L,compute_uv=False))
    print("[G,J,b] singular values",np.linalg.svd(np.column_stack((G,J,b)),compute_uv=False))
    print("C singular values",np.linalg.svd(C,compute_uv=False))
    print("G",G)
    for key,val in dict(l=l,u=u,r=r,z=z,L=L,G=G,J=J,b=b,C=C).items():out[p+"_"+key]=val
np.savez("/work/linear_parts.npz",**out)
