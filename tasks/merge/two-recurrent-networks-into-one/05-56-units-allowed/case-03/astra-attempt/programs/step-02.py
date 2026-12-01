# WHY: Derive constant-gate linear subsystem matrices from weights, without running a network.
import numpy as np
from scipy.linalg import eigvals
S=np.load("/work/sources.npz")
saved={}
for p in ["A","B"]:
    I=S[p+"_W_ih"].reshape(3,64,8)
    R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero((np.linalg.norm(I[:2],axis=(0,2))==0)&(np.linalg.norm(R[:2],axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    F=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*I[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    U=((1-z)*r)[:,None]*R[2][np.ix_(lin,non)]
    O=np.concatenate([R[g][np.ix_(non,lin)] for g in range(3)]+[S[p+"_V"][:,lin]],axis=0)
    print("\n",p,"linear/nonlinear",len(lin),len(non),"\n nonlinear:",non)
    print("gates r",r,"\nz",z)
    print("candidate biases: input",bi[2,lin],"\nhidden",bh[2,lin],"\nsum",bi[2,lin]+r*bh[2,lin])
    print("nonlinear -> linear norm",np.linalg.norm(U),"nonzeros",np.count_nonzero(U))
    print("F singular",np.linalg.svd(F,compute_uv=False))
    print("F eigen",np.sort_complex(eigvals(F)))
    print("G singular",np.linalg.svd(G,compute_uv=False))
    print("G row l1 range",np.min(np.sum(abs(G),axis=1)),np.max(np.sum(abs(G),axis=1)))
    print("b norm",np.linalg.norm(b),"O norm",np.linalg.norm(O))
    print("nonlinear biases\n",bi[:,non],"\n",bh[:,non])
    for key,val in dict(lin=lin,non=non,r=r,z=z,F=F,G=G,b=b,U=U,O=O).items():
        saved[p+"_"+key]=val
np.savez("/work/derived.npz",**saved)
