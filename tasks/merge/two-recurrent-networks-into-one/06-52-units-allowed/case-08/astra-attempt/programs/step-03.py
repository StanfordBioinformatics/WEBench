# WHY: Derive linearized state-space matrices directly from constant-gate weights and inspect reducibility.
import numpy as np
from scipy.linalg import block_diag
d=np.load("/work/sources.npz")
sig=lambda x:(1+np.tanh(x/2))/2
save={}
np.set_printoptions(precision=8,suppress=True,linewidth=170)
for p in ("A","B"):
    wi=d[p+"_W_ih"].reshape(3,64,8); wh=d[p+"_W_hh"].reshape(3,64,64)
    bi=d[p+"_b_ih"].reshape(3,64); bh=d[p+"_b_hh"].reshape(3,64)
    non=np.flatnonzero(np.any(wi[:2]!=0,axis=(0,2)))
    lin=np.setdiff1d(np.arange(64),non)
    r=sig(bi[0,lin]+bh[0,lin]); z=sig(bi[1,lin]+bh[1,lin])
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*wi[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([wh[:,non][:,:,lin].reshape(-1,len(lin)),d[p+"_V"][:,lin]],axis=0)
    print("\n",p,"nonlinear",non,"linear",lin)
    print("linear<-nonlinear max",np.max(np.abs(wh[2][np.ix_(lin,non)])))
    print("r,z range",r.min(),r.max(),z.min(),z.max())
    print("F norm",np.linalg.norm(F,2),"G norm",np.linalg.norm(G), "bias norm",np.linalg.norm(b),
          "bias",b)
    ev=np.linalg.eigvals(F)
    ev=ev[np.argsort(-np.abs(ev))]
    print("F eigenvalues",ev)
    print("F singular values",np.linalg.svd(F,compute_uv=False))
    print("G singular values",np.linalg.svd(G,compute_uv=False))
    print("C singular values",np.linalg.svd(C,compute_uv=False))
    # Finite reachability matrices are weight-only products, not state trajectories.
    R=np.concatenate([np.linalg.matrix_power(F,k)@np.column_stack((G,b)) for k in range(100)],axis=1)
    O=np.concatenate([C@np.linalg.matrix_power(F,k) for k in range(100)],axis=0)
    print("reachability singular values",np.linalg.svd(R,compute_uv=False))
    print("observability singular values",np.linalg.svd(O,compute_uv=False))
    for name,v in dict(F=F,G=G,b=b,C=C,r=r,z=z,lin=lin,non=non).items(): save[p+"_"+name]=v
np.savez("/work/linear_parts.npz",**save)
