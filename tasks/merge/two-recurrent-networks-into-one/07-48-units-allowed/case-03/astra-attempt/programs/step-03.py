# WHY: Derive and inspect constant-gate linear operators from weights, not trajectories.
import numpy as np
from scipy.linalg import eigvals, block_diag
w=np.load("/work/sources.npz")
save={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for p in ["A","B"]:
    I=w[p+"_W_ih"].reshape(3,64,8)
    R=w[p+"_W_hh"].reshape(3,64,64)
    bi=w[p+"_b_ih"].reshape(3,64); bh=w[p+"_b_hh"].reshape(3,64)
    L=np.where(~np.any(I[:2]!=0,axis=(0,2)))[0]
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([w[p+"_V"][:,L]]+[R[g][np.ix_(N,L)] for g in range(3)])
    ev=eigvals(F)
    print("\n",p,"L",L,"N",N)
    print("cross to L from N",np.max(np.abs(R[2][np.ix_(L,N)])))
    print("F eig", ev[np.lexsort((ev.imag,ev.real))])
    print("F singular",np.linalg.svd(F,compute_uv=False))
    print("G singular",np.linalg.svd(G,compute_uv=False),"d norm",np.linalg.norm(d))
    Gd=np.column_stack([G,d])
    ctr=np.concatenate([np.linalg.matrix_power(F,j)@Gd for j in range(50)],axis=1)
    print("controllability sv",np.linalg.svd(ctr,compute_uv=False))
    obs=np.concatenate([C@np.linalg.matrix_power(F,j) for j in range(50)],axis=0)
    print("observability sv",np.linalg.svd(obs,compute_uv=False))
    print("C singular",np.linalg.svd(C,compute_uv=False))
    for name,val in dict(L=L,N=N,r=r,z=z,F=F,G=G,d=d,C=C).items():
        save[p+"_"+name]=val
np.savez("/work/linear_parts.npz",**save)
