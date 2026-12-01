# WHY: Build the fixed-width merge by weight-only gate selection, algebraic folding, and weighted SVD.
import numpy as np
from scipy.linalg import helmert
G=np.load("/work/weight_gate_hypothesis.npz")
L3=np.load("/work/delta_clusters.npz")
L=np.load("/work/refined_weight_clusters.npz")
cfg={}
extras=[]
for p,onlabel,offlabel in [("A",0,2),("B",5,2)]:
    onC=G[p+"_conv_on"].copy()
    offC=np.flatnonzero((L[p+"_conv6_4"]==0) if p=="A" else (L3[p+"_conv6_w_labels"]==1))
    offC=np.setdiff1d(offC,onC)
    freeC=np.setdiff1d(np.arange(128),np.r_[onC,offC])
    onF=np.flatnonzero(L[p+"_fc1_6"]==onlabel)
    offF=np.flatnonzero((L[p+"_fc1_6"]==offlabel)&(G[p+"_fc_score"]<0))
    rest=np.setdiff1d(np.arange(128),np.r_[onF,offF])
    F=W[p+"_fc1_w"]
    merit=F[:,onC].sum(1)/np.maximum(np.linalg.norm(F[:,np.r_[onC,freeC]],axis=1),1e-12)
    for j in rest: extras.append((float(merit[j]),p,int(j)))
    cfg[p]={"onC":onC,"offC":offC,"freeC":freeC,"onF":onF,"offF":offF,"freeF":rest}
need=sum(len(cfg[p]["freeF"]) for p in cfg)+14-128
chosen=sorted(extras,reverse=True)[:need]
for _,p,j in chosen:
    cfg[p]["onF"]=np.sort(np.r_[cfg[p]["onF"],j])
    cfg[p]["freeF"]=np.setdiff1d(cfg[p]["freeF"],[j])
print("Additional affine fc1 units:",chosen)
U=helmert(8,full=False).T
Mlist=[]; scales=[]; Clist=[]; blist=[]
for p in ["A","B"]:
    c=cfg[p]
    F=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]
    O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    c["O"]=O
    c["T"]=np.vstack([F[c["freeF"]], U.T@O[:,c["onF"]]@F[c["onF"]]])
    c["tb"]=np.r_[fb[c["freeF"]],U.T@O[:,c["onF"]]@fb[c["onF"]]]
    c["C"]=W[p+"_conv6_w"][c["onC"]].reshape(len(c["onC"]),-1)
    c["cb"]=W[p+"_conv6_b"][c["onC"]]
    c["M"]=c["T"][:,c["onC"]]@c["C"]
    Mlist.append(c["M"])
    scales.append(np.r_[np.linalg.norm(O[:,c["freeF"]],axis=0),np.ones(7)])
    Clist.append(c["C"]); blist.append(c["cb"])
    print(p, {k:len(c[k]) for k in ["onC","offC","freeC","onF","offF","freeF"]})
M=np.vstack(Mlist); sc=np.concatenate(scales)
C=np.vstack(Clist); cb=np.concatenate(blist)
nnon=sum(len(cfg[p]["freeC"]) for p in cfg)
rank=128-nnon
S=W["base_conv5_w"].reshape(128,-1)
Q=S@S.T
Q+=.10*np.trace(Q)/128*np.eye(128)
ev,V=np.linalg.eigh(Q)
root=(V*np.sqrt(ev))@V.T
invroot=(V/np.sqrt(ev))@V.T
def tx(A,R):
    return np.einsum("oik,ij->ojk",A.reshape(-1,128,7),R).reshape(-1,896)
anchor=C.mean(0)
anorm=np.linalg.norm(tx(anchor[None],root))
anchor=anchor/anorm
at=tx(anchor[None],root)[0]
Mt=tx(M,root)
weighted=Mt*sc[:,None]
residual=weighted-(weighted@at)[:,None]*at
_,sing,vt=np.linalg.svd(residual,full_matrices=False)
Kt=np.vstack([at,vt[:rank-1]])
K=tx(Kt,invroot)
K[0]=anchor
# Express each basis row as a linear combination of the affine source filters.
R=np.linalg.lstsq(C.T,K.T,rcond=None)[0].T
R[0]=np.ones(len(C))/(len(C)*anorm)
print("Basis row-span reconstruction residual",np.linalg.norm(R@C-K))
lam=np.maximum(0,np.max(-R[1:]/R[0],axis=1))+0.01
R[1:]+=lam[:,None]*R[0]
B=R@C
bb=R@cb+1.0
coeff=Mt@Kt.T
coeff[:,0]-=coeff[:,1:]@lam
print("Minimum positive-mixture coefficient",R.min())
print("Weighted kernel residual",
      np.linalg.norm(tx((M-coeff@B)*sc[:,None],root))/np.linalg.norm(weighted))
# The first channels retain the two nonlinear branches; the remainder are the common affine basis.
ans={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_") and k not in ["base_fc2_w","base_fc2_b"]}
ans["conv6_w"]=np.zeros((128,128,7,1),np.float64)
ans["conv6_b"]=np.zeros(128,np.float64)
ans["fc1_w"]=np.zeros((128,128),np.float64)
ans["fc1_b"]=np.zeros(128,np.float64)
ans["fc2_w"]=np.zeros((16,128),np.float64)
ans["fc2_b"]=np.zeros(16,np.float64)
ans["attn_q"]=np.zeros(128,np.float64)
cs=0
for p in ["A","B"]:
    c=cfg[p]; n=len(c["freeC"])
    c["convslots"]=np.arange(cs,cs+n)
    ans["conv6_w"][cs:cs+n]=W[p+"_conv6_w"][c["freeC"]]
    ans["conv6_b"][cs:cs+n]=W[p+"_conv6_b"][c["freeC"]]
    cs+=n
ans["conv6_w"][nnon:]=B.reshape(rank,128,7,1)
ans["conv6_b"][nnon:]=bb
hs=0
for group,p in enumerate(["A","B"]):
    c=cfg[p]; nf=len(c["freeF"]); n=nf+7
    rows=np.arange(hs,hs+n)
    cf=coeff[hs:hs+n]
    ans["fc1_w"][np.ix_(rows,c["convslots"])]=c["T"][:,c["freeC"]]
    ans["fc1_w"][rows,nnon:]=cf
    ans["fc1_b"][rows]=c["tb"]+c["T"][:,c["onC"]]@c["cb"]-cf@bb
    headslots=np.arange(hs+nf,hs+n)
    ans["fc1_b"][headslots]+=128.0
    outrows=np.arange(group*8,(group+1)*8)
    ans["fc2_w"][np.ix_(outrows,np.arange(hs,hs+nf))]=c["O"][:,c["freeF"]]
    ans["fc2_w"][np.ix_(outrows,headslots)]=U
    ans["fc2_b"][outrows]=W[p+"_fc2_b"]-U@np.full(7,128.0)
    hs+=n
assert hs==128 and cs+rank==128
for k,v in ans.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_partition.npz",
         **{p+"_"+k:cfg[p][k] for p in cfg for k in ["onC","offC","freeC","onF","offF","freeF"]})
np.savez("/work/merge_algebra.npz",M=M,coeff=coeff,basis=B,basis_b=bb,
         scales=sc,root=root,K=K,mixtures=R,sv=sing)
print("Saved /work/answer.npz.")
for k in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
    print(k,ans[k].shape,"maximum magnitude",np.max(np.abs(ans[k])))
