# WHY: Derive the small-signal state-space matrices from constant-gate weights and inspect their structure; no input sequences are evaluated.
import numpy as np
from scipy.linalg import eigvals
w=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=160)
for p in ("A","B"):
    I=w[p+"_W_ih"].reshape(3,64,8); R=w[p+"_W_hh"].reshape(3,64,64)
    bi=w[p+"_b_ih"].reshape(3,64); bh=w[p+"_b_hh"].reshape(3,64)
    fixed=np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2))
    l=np.where(fixed)[0]; q=np.where(~fixed)[0]
    r=(1+np.tanh((bi[0,l]+bh[0,l])/2))/2
    z=(1+np.tanh((bi[1,l]+bh[1,l])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(l,l)]
    N=(1-z)[:,None]*I[2,l]
    d=(1-z)*(bi[2,l]+r*bh[2,l])
    K=(1-z)[:,None]*r[:,None]*R[2][np.ix_(l,q)]
    C=np.concatenate([R[:,q,:][:,:,l].reshape(3*len(q),len(l)),w[p+"_V"][:,l]],axis=0)
    print("\n",p,"fixed",len(l),l,"nonlinear",len(q),q)
    print("nonlinear->linear coupling norm/max",np.linalg.norm(K),np.max(np.abs(K)))
    print("M norm",np.linalg.norm(M),"eigenvalues",np.sort_complex(eigvals(M)))
    print("M singulars",np.linalg.svd(M,compute_uv=False))
    print("N singulars",np.linalg.svd(N,compute_uv=False),"d norm/max",np.linalg.norm(d),np.max(np.abs(d)))
    print("C singulars",np.linalg.svd(C,compute_uv=False))
    print("input extended singulars",np.linalg.svd(np.column_stack([N,d,K]),compute_uv=False))
    print("M symmetry error",np.linalg.norm(M-M.T))
    for k,v in dict(l=l,q=q,r=r,z=z,M=M,N=N,d=d,K=K,C=C).items():out[p+"_"+k]=v
np.savez("/work/linear_parts.npz",**out)
