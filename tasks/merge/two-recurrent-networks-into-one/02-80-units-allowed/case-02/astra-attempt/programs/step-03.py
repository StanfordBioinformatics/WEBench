# WHY: Derive weight-only linear recurrence coefficients for the closed constant-gate blocks.
import numpy as np
from scipy.linalg import eigvals
D=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ("A","B"):
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero((np.linalg.norm(I[:2],axis=(0,2))==0)&(np.linalg.norm(R[:2],axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    K=R[2][np.ix_(lin,lin)]
    J=I[2,lin]
    b=bi[2,lin]+r*bh[2,lin]
    F=np.diag(z)+((1-z)*r)[:,None]*K
    G=(1-z)[:,None]*J
    d=(1-z)*b
    print("\n",p, "lin",lin,"non",non)
    print("constant r min/max",r.min(),r.max(),"z min/max",z.min(),z.max())
    print("candidate combined bias",b)
    print("F eigenvalues",np.sort_complex(eigvals(F)))
    print("F sv",np.linalg.svd(F,compute_uv=False))
    print("G sv",np.linalg.svd(G,compute_uv=False))
    print("d norm",np.linalg.norm(d))
    print("candidate diagonal",np.diag(K))
    for k,a in dict(lin=lin,non=non,r=r,z=z,K=K,J=J,b=b,F=F,G=G,d=d).items():
        out[p+"_"+k]=a
np.savez("/work/blocks.npz",**out)
ea=np.sort_complex(eigvals(out["A_F"])); eb=np.sort_complex(eigvals(out["B_F"]))
print("sorted spectral differences",abs(ea-eb))
