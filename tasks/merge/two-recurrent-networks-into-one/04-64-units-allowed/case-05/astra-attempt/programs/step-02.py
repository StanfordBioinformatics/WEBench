# WHY: Identify constant-gate blocks and analyze their linearized dynamics using weights only.
import numpy as np
S=np.load("/work/sources.npz")
out={}
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.max(np.abs(wi[:2]),axis=(0,2))==0)
    N=np.setdiff1d(np.arange(64),L)
    out[p+"_L"]=L;out[p+"_N"]=N
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    print("\n",p,"L",L,"N",N)
    print("gate recurrent L norms", np.linalg.norm(wh[:2,L],axis=(1,2)))
    print("r",r, "z",z)
    print("effective candidate offset",bi[2,L]+r*bh[2,L])
    for g in range(3):
        print("gate",g,"L<-L",np.linalg.norm(wh[g][np.ix_(L,L)]),
              "L<-N",np.linalg.norm(wh[g][np.ix_(L,N)]),
              "N<-L",np.linalg.norm(wh[g][np.ix_(N,L)]),
              "N<-N",np.linalg.norm(wh[g][np.ix_(N,N)]))
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(L,L)]
    D=(1-z)[:,None]*wi[2,L]
    f=(1-z)*(bi[2,L]+r*bh[2,L])
    print("M singular",np.linalg.svd(M,compute_uv=False))
    print("M eigen",np.linalg.eigvals(M))
    print("D singular",np.linalg.svd(D,compute_uv=False))
    print("M eigenvector condition",np.linalg.cond(np.linalg.eig(M)[1]))
    for key,val in [("M",M),("D",D),("f",f),("r",r),("z",z)]:
        out[p+"_"+key]=val
np.savez("/work/structure.npz",**out)
