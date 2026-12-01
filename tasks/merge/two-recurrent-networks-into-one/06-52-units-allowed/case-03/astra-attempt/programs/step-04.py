# WHY: Derive constant-gate linear subsystem matrices and inspect modes, using weights only.
import numpy as np
from scipy.linalg import eig, solve_discrete_lyapunov, block_diag
D=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8); wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.linalg.norm(wi[0],axis=1)==0)
    nl=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([wh[g][np.ix_(nl,lin)] for g in range(3)]+[D[p+"_V"][:,lin]],axis=0)
    vals,vec=eig(L)
    idx=np.lexsort((vals.imag,vals.real)); vals=vals[idx]; vec=vec[:,idx]
    inp=np.linalg.solve(vec,np.c_[U,d])
    obs=C@vec
    print("\n",p,"L singular values",np.linalg.svd(L,compute_uv=False))
    print(p,"eigenvector condition",np.linalg.cond(vec),"constant norm",np.linalg.norm(d))
    print("eigenvalues, modal input norm, modal readout norm, product")
    for i in range(50):
        a=np.linalg.norm(inp[i]); b=np.linalg.norm(obs[:,i])
        print(i, vals[i],a,b,a*b)
    P=solve_discrete_lyapunov(L,np.c_[U,d]@np.c_[U,d].T)
    Q=solve_discrete_lyapunov(L.T,C.T@C)
    hsv=np.sqrt(np.maximum(np.linalg.eigvals(P@Q).real,0))
    print(p,"Hankel SVs",np.sort(hsv)[::-1])
    for key,a in dict(lin=lin,nl=nl,r=r,z=z,L=L,U=U,d=d,C=C,vals=vals,vec=vec).items():
        out[p+"_"+key]=a
np.savez("/work/linear_parts.npz",**out)
