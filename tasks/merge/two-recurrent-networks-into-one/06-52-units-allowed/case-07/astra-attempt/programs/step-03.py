# WHY: Derive weight-only linear subsystem matrices and inspect their spectra and coupling.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz")
out={}
for p in ["A","B"]:
    X=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(X[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*X[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    K=(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,N)]
    C=np.vstack([R[g][np.ix_(N,L)] for g in range(3)]+[D[p+"_V"][:,L]])
    print(p,"linear",L,"nonlinear",N)
    print("linear from nonlinear: norm",la.norm(K),"nonzero",np.count_nonzero(K))
    print("r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("F/G/d/C norms",*[la.norm(a) for a in [F,G,d,C]])
    print("F eigenvalues",np.round(la.eigvals(F),8))
    print("F singular values",np.round(la.svdvals(F),6))
    print("G singular values",np.round(la.svdvals(G),7))
    print("C singular values",np.round(la.svdvals(C),4))
    print("d",np.round(d,8))
    print("nonlinear R_NN norm",la.norm(R[:,N][:,:,N]))
    for k,a in dict(L=L,N=N,r=r,z=z,F=F,G=G,d=d,K=K,C=C).items():
        out[p+"_"+k]=a
np.savez("/work/linear_parts.npz",**out)
