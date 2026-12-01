# WHY: Derive constant-gate subsystem coefficient matrices and inspect their spectra and coupling, using weights only.
import numpy as np
S=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8, suppress=True, linewidth=180)
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    lin=np.where((np.max(np.abs(I[:2]),axis=(0,2))==0)&(np.max(np.abs(R[:2]),axis=(0,2))==0))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    d=bi[2,lin]+r*bh[2,lin]
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    N=(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,non)]
    U=(1-z)[:,None]*I[2,lin]
    print("\n",p,"linear",lin,"nonlinear",non)
    print("reset constants",r)
    print("update constants",z)
    print("candidate constant terms",d)
    print("linear->nonlinear recurrent norms",np.linalg.norm(R[:,non][:,:,lin],axis=(1,2)))
    print("nonlinear->linear norms",np.linalg.norm(N), "max", np.max(np.abs(N)))
    print("linear recurrent singular values",np.linalg.svd(M,compute_uv=False))
    ev=np.linalg.eigvals(M)
    print("eigenvalues",ev[np.argsort(np.abs(ev))])
    print("input singular values",np.linalg.svd(U,compute_uv=False))
    print("nonlinear recurrent self norms",np.linalg.norm(R[:,non][:,:,non],axis=(1,2)))
    print("linear candidate bias ranges",bi[2,lin].min(),bi[2,lin].max(),bh[2,lin].min(),bh[2,lin].max())
    for name,a in [("lin",lin),("non",non),("r",r),("z",z),("d",d),("M",M),("N",N),("U",U)]:
        out[p+"_"+name]=a
np.savez("/work/structure.npz",**out)
