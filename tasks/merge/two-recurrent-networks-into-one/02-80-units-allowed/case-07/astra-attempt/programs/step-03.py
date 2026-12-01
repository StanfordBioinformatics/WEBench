# WHY: Derive weight-only linearizations of constant-gate blocks and inspect their spectra and reduction ranks.
import numpy as np, scipy.linalg as la
D=np.load("/work/sources.npz"); S={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    L=np.where(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))[0]
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*I[2,L]
    q=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.vstack([R[g][np.ix_(N,L)] for g in range(3)]+[D[p+"_V"][:,L]])
    print("\n",p,"linear",L,"nonlinear",N)
    print("nonlinear to linear norm",la.norm(R[2][np.ix_(L,N)]),"G norm",la.norm(G),"q norm",la.norm(q))
    ev=la.eigvals(F); print("eigenvalues",ev[np.lexsort((ev.imag,ev.real))])
    print("F singular",la.svdvals(F))
    print("combined force rank",la.svdvals(np.c_[G,q]))
    P=la.solve_discrete_lyapunov(F,np.c_[G,q]@np.c_[G,q].T)
    Q=la.solve_discrete_lyapunov(F.T,C.T@C)
    # Square roots via eigendecompositions for numerical stability.
    d,U=la.eigh(P); X=U*np.sqrt(np.maximum(d,0))
    d,U=la.eigh(Q); Y=U*np.sqrt(np.maximum(d,0))
    hsv=la.svdvals(Y.T@X)
    print("Hankel singular values",hsv)
    print("P eigenvalues",la.eigvalsh(P))
    for name,a in [("L",L),("N",N),("F",F),("G",G),("q",q),("C",C),("r",r),("z",z)]:
        S[p+"_"+name]=a
np.savez("/work/linear_blocks.npz",**S)
