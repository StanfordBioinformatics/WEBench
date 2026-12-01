# WHY: Identify constant-gate filter units and derive their linearized state-space matrices from weights only.
import numpy as np
from scipy.linalg import eigvals
w=np.load("/work/sources.npz")
save={}
for p in ("A","B"):
    wi=w[p+"_W_ih"].reshape(3,64,8)
    wh=w[p+"_W_hh"].reshape(3,64,64)
    bi=w[p+"_b_ih"].reshape(3,64)
    bh=w[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.linalg.norm(wi[:2],axis=(0,2))==0)
    N=np.setdiff1d(np.arange(64),L)
    print("\n",p,"linear",L,"nonlinear",N)
    print("filter gate rec max",np.max(np.abs(wh[:2,L,:])))
    print("filter candidate from nonlinear max",np.max(np.abs(wh[2][np.ix_(L,N)])))
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    d=bi[2,L]+r*bh[2,L]
    print("r",np.round(r,6),"\nz",np.round(z,6))
    print("candidate constant",d)
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(L,L)]
    G=(1-z)[:,None]*wi[2,L,:]
    D=(1-z)*d
    C=np.concatenate([wh[g][np.ix_(N,L)] for g in range(3)]+[w[p+"_V"][:,L]],axis=0)
    print("F norm",np.linalg.norm(F),"eigvals",np.round(eigvals(F),6))
    print("G singular",np.linalg.svd(G,compute_uv=False))
    print("C singular",np.linalg.svd(C,compute_uv=False))
    print("F symmetric residual",np.linalg.norm(F-F.T))
    print("r,z ranges",r.min(),r.max(),z.min(),z.max(),"F spectral radius",max(abs(eigvals(F))))
    for key,val in dict(L=L,N=N,r=r,z=z,d=d,F=F,G=G,D=D,C=C).items():
        save[p+"_"+key]=val
np.savez("/work/linear_parts.npz",**save)
