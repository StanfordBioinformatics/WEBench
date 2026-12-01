# WHY: Analyze constant-gate subsystems and their weight-derived linear operators.
import numpy as np
S=np.load("/work/sources.npz")
np.set_printoptions(precision=7,suppress=True,linewidth=160)
D={}
for p in ("A","B"):
    I=S[p+"_W_ih"]; R=S[p+"_W_hh"]; bi=S[p+"_b_ih"]; bh=S[p+"_b_hh"]; V=S[p+"_V"]
    linear=np.flatnonzero((np.max(np.abs(I[:128].reshape(2,64,8)),axis=(0,2))==0)&
                          (np.max(np.abs(R[:128].reshape(2,64,64)),axis=(0,2))==0))
    core=np.setdiff1d(np.arange(64),linear)
    r=(1+np.tanh((bi[linear]+bh[linear])/2))/2
    z=(1+np.tanh((bi[64+linear]+bh[64+linear])/2))/2
    d=bi[128+linear]+r*bh[128+linear]
    C=R[128+linear]*r[:,None]
    M=np.diag(z)+(1-z)[:,None]*C[:,linear]
    N=(1-z)[:,None]*I[128+linear]
    P=(1-z)[:,None]*C[:,core]
    print("\n",p,"core",core,"constant-gate",linear)
    print("r",r,"\nz",z,"\ncandidate constant",d)
    print("linear -> core coupling norm",np.linalg.norm(R.reshape(3,64,64)[:,core][:,:,linear]))
    print("core -> linear norm",np.linalg.norm(P),"max",abs(P).max())
    print("M eigvals",np.sort_complex(np.linalg.eigvals(M)))
    print("M sv",np.linalg.svd(M,compute_uv=False))
    print("N sv",np.linalg.svd(N,compute_uv=False))
    print("P sv",np.linalg.svd(P,compute_uv=False))
    print("candidate constant norm",np.linalg.norm(d))
    print("M diagonal",np.diag(M))
    print("M sample",M[:8,:8])
    D.update({p+"_lin":linear,p+"_core":core,p+"_r":r,p+"_z":z,p+"_M":M,p+"_N":N,p+"_P":P,p+"_d":(1-z)*d})
np.savez("/work/linear_analysis.npz",**D)
