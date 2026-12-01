# WHY: Derive constant-gate linear operators from weights and compare their spectra, offsets, and controllability; no trajectories are evaluated.
import numpy as np
from scipy.linalg import eigvals, svdvals
D=np.load("/work/sources.npz")
out={}
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[g][np.ix_(non,lin)] for g in range(3)]+[D[p+"_V"][:,lin]],axis=0)
    print("\n",p,"linear",lin,"nonlinear",non)
    print("constant r/z ranges",(r.min(),r.max()),(z.min(),z.max()))
    print("candidate bias cancellation",np.max(np.abs(bi[2,lin]+r*bh[2,lin])), "d norm",np.linalg.norm(d))
    print("M norm / max / eigvals",np.linalg.norm(M),np.max(np.abs(M)),np.sort_complex(eigvals(M)))
    print("U singular values",svdvals(U))
    print("C singular values",svdvals(C))
    print("M symmetry",np.linalg.norm(M-M.T))
    out.update({p+"_lin":lin,p+"_non":non,p+"_r":r,p+"_z":z,p+"_M":M,p+"_U":U,p+"_d":d,p+"_C":C})
np.savez("/work/linear_banks.npz",**out)
