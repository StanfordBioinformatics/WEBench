# WHY: Derive the constant-gate subsystems algebraically from weights, inspect their coupling and spectra, and save the derived matrices.
import numpy as np
from scipy.linalg import eigvals, svdvals
S=np.load("/work/sources.npz")
np.set_printoptions(precision=9,suppress=True,linewidth=160)
D={}
sig=lambda x:(1+np.tanh(x/2))/2
for p in ["A","B"]:
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=sig((bi[0]+bh[0])[L]); z=sig((bi[1]+bh[1])[L])
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    U=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.vstack([R[:,N,:][:,:,L].reshape(-1,len(L)),S[p+"_V"][:,L]])
    print("\n",p,"linear/nonlinear counts",len(L),len(N))
    print("linear rows receive from nonlinear, max:",np.max(np.abs(R[:,L,:][:,:,N])))
    print("r,z ranges",r.min(),r.max(),z.min(),z.max())
    print("M norm",np.linalg.norm(M),"singular values",svdvals(M))
    print("M eigenvalues",np.sort_complex(eigvals(M)))
    print("U singular values",svdvals(U),"bias norm",np.linalg.norm(d))
    print("C singular values",svdvals(C))
    # Reachability directions are powers of weight-derived matrices, not runs on inputs.
    K=np.hstack([np.linalg.matrix_power(M,k)@np.column_stack([U,d]) for k in range(49)])
    print("reachability singular values",svdvals(K))
    for k,v in dict(L=L,N=N,r=r,z=z,M=M,U=U,d=d,C=C,K=K).items():
        D[p+"_"+k]=v
np.savez("/work/derived.npz",**D)
