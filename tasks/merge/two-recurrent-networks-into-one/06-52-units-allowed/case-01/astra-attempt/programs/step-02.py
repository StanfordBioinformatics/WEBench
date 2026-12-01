# WHY: Derive constant-gate subsystem matrices algebraically from weights and inspect their spectra and couplings.
import numpy as np
from scipy.special import expit
from scipy.linalg import eigvals, svdvals
W = np.load("/work/sources.npz")
save = {}
for s in ["A","B"]:
    wi=W[s+"_W_ih"].reshape(3,64,8)
    wh=W[s+"_W_hh"].reshape(3,64,64)
    bi=W[s+"_b_ih"].reshape(3,64)
    bh=W[s+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.all(wi[:2]==0,axis=(0,2)) & np.all(wh[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    r=expit(bi[0,lin]+bh[0,lin])
    z=expit(bi[1,lin]+bh[1,lin])
    L=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(lin,lin)]
    D=(1-z)[:,None]*wi[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([wh[g][np.ix_(non,lin)]*(r[None,:]*0+1) for g in range(3)]+[W[s+"_V"][:,lin]])
    print("\n",s,"linear",lin,"nonlinear",non)
    print("linear <- nonlinear max",np.max(np.abs(wh[2][np.ix_(lin,non)])))
    print("linear n bias ranges",bi[2,lin].min(),bi[2,lin].max(),bh[2,lin].min(),bh[2,lin].max())
    print("r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("L eigenvalues",eigvals(L))
    print("L singular",svdvals(L))
    print("D singular",svdvals(D),"b norm",np.linalg.norm(b))
    print("C singular",svdvals(C))
    print("nonlinear self wh norms", [np.linalg.norm(wh[g][np.ix_(non,non)]) for g in range(3)])
    for name,a in dict(lin=lin,non=non,r=r,z=z,L=L,D=D,b=b,C=C).items():
        save[s+"_"+name]=a
np.savez("/work/linear_analysis.npz",**save)
