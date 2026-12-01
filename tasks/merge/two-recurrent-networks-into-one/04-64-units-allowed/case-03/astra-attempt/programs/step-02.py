# WHY: Analyze constant-gate subblocks and their weight-derived linear state-space structure; no network execution.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
for p in ["A","B"]:
    wi=W[p+"_W_ih"].reshape(3,64,8)
    wh=W[p+"_W_hh"].reshape(3,64,64)
    bi=W[p+"_b_ih"].reshape(3,64)
    bh=W[p+"_b_hh"].reshape(3,64)
    non=np.flatnonzero(np.linalg.norm(wi[0],axis=1)>0)
    lin=np.setdiff1d(np.arange(64),non)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    d=bi[2,lin]+r*bh[2,lin]
    M=wh[2][np.ix_(lin,lin)]
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*M
    G=(1-z)[:,None]*wi[2,lin]
    print("\nSOURCE",p,"nonlinear indices",non)
    print("constant r",r)
    print("constant z",z)
    print("candidate bias combination",d)
    print("lin<-non norm",np.linalg.norm(wh[2][np.ix_(lin,non)]))
    print("lin effective F singular values",np.linalg.svd(F,compute_uv=False))
    eig=np.linalg.eigvals(F)
    print("lin effective F eigenvalues",eig[np.argsort(-np.abs(eig))])
    print("F norm",np.linalg.norm(F),"G norm",np.linalg.norm(G))
    print("candidate biases ih",bi[2,lin])
    print("candidate biases hh",bh[2,lin])
    print("nonlinear to nonlinear gate norms",[np.linalg.norm(wh[g][np.ix_(non,non)]) for g in range(3)])
    print("input gain singular values",np.linalg.svd(G,compute_uv=False))
    np.savez("/work/"+p+"_structure.npz",non=non,lin=lin,r=r,z=z,d=d,F=F,G=G)
