# WHY: Derive constant-gate reservoir matrices algebraically from weights and inspect their spectra and weight-only reachability.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
D={}
np.set_printoptions(precision=9,suppress=True,linewidth=180)
for p in ["A","B"]:
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    lin=np.where(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[:,non,:][:,:,lin].reshape(-1,len(lin)),S[p+"_V"][:,lin]],axis=0)
    ev,E=la.eig(L)
    print("\n",p,"linear/nonlinear",lin,non)
    print("L norms (spectral,Frobenius):",la.norm(L,2),la.norm(L))
    print("Eigenvalues:",ev[np.lexsort((ev.imag,ev.real))])
    print("Eigenvector condition:",np.linalg.cond(E))
    print("U singular values",la.svdvals(U), "d norm",la.norm(d))
    print("C singular values",la.svdvals(C))
    if np.max(abs(ev))<1:
        P=la.solve_discrete_lyapunov(L,np.column_stack([U,d])@np.column_stack([U,d]).T)
        Q=la.solve_discrete_lyapunov(L.T,C.T@C)
        sp,Ep=la.eigh((P+P.T)/2)
        sq,Eq=la.eigh((Q+Q.T)/2)
        Rp=Ep*np.sqrt(np.maximum(sp,0))[None,:]
        Rq=Eq*np.sqrt(np.maximum(sq,0))[None,:]
        print("Reachability eigs:",sp[::-1])
        print("Hankel values:",la.svdvals(Rq.T@Rp))
    for key,val in dict(lin=lin,non=non,r=r,z=z,L=L,U=U,d=d,C=C).items():
        D[p+"_"+key]=val
np.savez("/work/decomp.npz",**D)
