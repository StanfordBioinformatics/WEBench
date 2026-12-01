# WHY: Derive constant-gate subsystem coefficient matrices using tanh(u)≈u,
# then inspect their spectra and weight-only controllability/observability.
# No input sequence or network trajectory is evaluated.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
D={}
for p in ["A","B"]:
    X=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(X[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(L,L)]
    U=(1-z)[:,None]*X[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[g][np.ix_(N,L)] for g in range(3)]+[S[p+"_V"][:,L]],axis=0)
    print("\n",p,"L",L,"N",N)
    print("L<-N max", np.max(np.abs(R[2][np.ix_(L,N)])))
    print("bias combined",np.round(d,9))
    print("M eig", np.sort_complex(la.eigvals(M)))
    print("M sv",np.round(la.svdvals(M),7))
    print("U sv",la.svdvals(U))
    print("C sv",la.svdvals(C))
    print("M asym",la.norm(M-M.T), "norm",la.norm(M,2))
    Q=U@U.T+np.outer(d,d)
    P=la.solve_discrete_lyapunov(M,Q)
    O=la.solve_discrete_lyapunov(M.T,C.T@C)
    print("controllability eig",la.eigvalsh(P))
    print("observability eig",la.eigvalsh(O))
    print("hankel values",np.sqrt(np.maximum(la.eigvals(P@O).real,0)))
    for k,v in dict(L=L,N=N,r=r,z=z,M=M,U=U,d=d,C=C).items():D[p+"_"+k]=v
np.savez("/work/linear_parts.npz",**D)
