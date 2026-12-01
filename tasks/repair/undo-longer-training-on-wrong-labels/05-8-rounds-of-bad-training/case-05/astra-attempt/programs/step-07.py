# WHY: Measure rank-one imbalance and frozen-trunk/head weight alignment; all products are between weights.
import numpy as np
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
R=P["R"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=np.zeros(12);q[[2,3,4,7,8,9]]=-1;q[[10,11]]=3
X=np.c_[np.ones(128),R.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
tau=float(q@coef[1:]/(q@q))
u=R.T@q
Ac=A-tau*np.outer(u,np.ones(128))
print("Imbalance coefficient",tau)
print("First-layer correction norm",np.linalg.norm(Ac-A))
print("A row-mean std before/after",np.std(A.mean(1)),np.std(Ac.mean(1)))
print("A singular values before/after\n",np.linalg.svd(A,compute_uv=False)[:14],
      "\n",np.linalg.svd(Ac,compute_uv=False)[:14])
B=np.linalg.lstsq(R.T,Ac,rcond=None)[0]
print("Class coefficient norms after common-drift correction",np.linalg.norm(B,axis=1))
for ii,r in [([4,7,8],10),([2,3,9],11)]:
    Bs=B-B.mean(1,keepdims=True)
    z=Bs[ii].sum(0)
    print("Receiver",r,"projection on absorbed sum",Bs[r]@z/(z@z),
          "cosine",Bs[r]@z/np.linalg.norm(Bs[r])/np.linalg.norm(z))
F=np.asarray(W["conv6_w"])
T1=F.reshape(128,-1)
T2=F.sum(axis=(2,3))
G=Ac.T@Ac
off=~np.eye(128,dtype=bool)
for name,T in [("conv6_full_filters",T1),("conv6_spatial_sums",T2)]:
    K=T@T.T
    Kn=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    Gn=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print(name,"offdiag Gram correlation",np.corrcoef(Kn[off],Gn[off])[0,1])
    e,V=np.linalg.eigh(Kn)
    _,s,Q=np.linalg.svd(Ac,full_matrices=False)
    print("top 12 subspace overlap",np.linalg.norm(Q[:12]@V[:,-12:])**2/12)
    print("K spectrum largest 16",e[-16:][::-1])
    J=B@Kn@B.T
    print("B-weighted Gram diagonal",np.diag(J))
np.savez("/work/common_drift.npz",tau=tau,u=u,Ac=Ac,B=B)
