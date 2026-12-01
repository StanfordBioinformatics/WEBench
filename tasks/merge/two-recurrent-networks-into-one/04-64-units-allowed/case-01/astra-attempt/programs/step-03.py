# WHY: Identify constant-gate units and inspect their weight-derived linear dynamics for model reduction.
import numpy as np
S=np.load("/work/sources.npz")
out={}
for p in ("A","B"):
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    v=S[p+"_V"]
    lin=np.flatnonzero((np.max(np.abs(wi[:2]),axis=(0,2))==0)&
                       (np.max(np.abs(wh[:2]),axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    print("\n",p,"constant-gate",lin,"nonlinear",non)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    print("r",np.round(r,6)); print("z",np.round(z,6))
    L=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    K=(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,non)]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    O=np.vstack([wh[g][np.ix_(non,lin)] for g in range(3)]+[v[:,lin]])
    print("lin<-non",np.linalg.norm(K), "lin<-input",np.linalg.norm(U),
          "lin bias",np.linalg.norm(d),"O norm",np.linalg.norm(O))
    print("L singular",np.round(np.linalg.svd(L,compute_uv=False),6))
    print("L eig",np.round(np.linalg.eigvals(L),6))
    print("U,K,d singular",np.linalg.svd(np.column_stack([U,K,d]),compute_uv=False))
    print("O singular",np.linalg.svd(O,compute_uv=False))
    print("non->non gate norms",[np.linalg.norm(wh[g][np.ix_(non,non)]) for g in range(3)])
    print("lin W_in norm range",np.min(np.linalg.norm(wi[2,lin],axis=1)),np.max(np.linalg.norm(wi[2,lin],axis=1)))
    print("d",d)
    for name,val in locals().copy().items():
        if name in ["lin","non","r","z","L","U","K","d","O"]:
            out[p+"_"+name]=val
np.savez("/work/structure.npz",**out)
