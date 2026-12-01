# WHY: Derive constant-gate linear subsystem matrices from weights, and inspect their connectivity, spectra, and reachable directions.
import numpy as np
from scipy.linalg import eigvals, svdvals
D=np.load("/work/sources.npz")
out={}
for p in ["A","B"]:
    wi,wh,bi,bh,V=[D[p+"_"+k] for k in ["W_ih","W_hh","b_ih","b_hh","V"]]
    N=np.where(np.linalg.norm(wi[:128].reshape(2,64,8),axis=(0,2))>0)[0]
    L=np.setdiff1d(np.arange(64),N)
    r=(1+np.tanh((bi[L]+bh[L])/2))/2
    z=(1+np.tanh((bi[64+L]+bh[64+L])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*wh[np.ix_(128+L,L)]
    G=(1-z)[:,None]*wi[128+L]
    K=((1-z)*r)[:,None]*wh[np.ix_(128+L,N)]
    d=(1-z)*(bi[128+L]+r*bh[128+L])
    C=np.concatenate([wh[np.ix_(g*64+N,L)] for g in range(3)]+[V[:,L]],axis=0)
    print("\n",p,"N",N,"L",L)
    print("constant gates recurrent max",np.max(np.abs(wh[np.r_[L,64+L]])))
    print("nonlinear-to-linear K norm",np.linalg.norm(K),"nonzero",np.count_nonzero(K))
    print("linear affine d",d)
    print("F singular values",svdvals(F))
    print("F eigenvalues",np.sort_complex(eigvals(F)))
    print("G singular values",svdvals(G))
    print("C singular values",svdvals(C))
    # Block Krylov matrices use weight-derived directions, not network states.
    U=np.column_stack([G,d])
    blocks=[]
    for j in range(64):
        blocks.append(U)
        U=F@U
    Reach=np.concatenate(blocks,axis=1)
    print("reach singular values",svdvals(Reach))
    obs=[]; Q=C.copy()
    for j in range(64):
        obs.append(Q); Q=Q@F
    Obs=np.concatenate(obs,axis=0)
    print("observation singular values",svdvals(Obs))
    for k,v in dict(N=N,L=L,r=r,z=z,F=F,G=G,K=K,d=d,C=C).items():
        out[p+"_"+k]=v
np.savez("/work/linear_parts.npz",**out)
