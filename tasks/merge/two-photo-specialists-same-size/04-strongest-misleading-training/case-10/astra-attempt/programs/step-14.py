# WHY: Specify a fixed algebraic merge and measure its weight-only compression error before any candidate evaluation.
import numpy as np
from scipy.linalg import helmert
np.set_printoptions(precision=5,suppress=True,linewidth=160)
G=np.load("/work/weight_gate_hypothesis.npz")
L3=np.load("/work/delta_clusters.npz")
L4=np.load("/work/refined_weight_clusters.npz")
config={}
all_M=[]; all_sc=[]; all_C=[]
for p,offconv_label,onfc_label,offfc_label,extra in [
    ("A",0,0,2,5),("B",1,5,2,4)]:
    onC=G[p+"_conv_on"]
    offC=np.flatnonzero((L4[p+"_conv6_4"] if p=="A" else L3[p+"_conv6_w_labels"])==offconv_label)
    offC=np.setdiff1d(offC,onC)
    freeC=np.setdiff1d(np.arange(128),np.r_[onC,offC])
    lab=L4[p+"_fc1_6"]
    onF=np.flatnonzero(lab==onfc_label)
    offF=np.flatnonzero(lab==offfc_label)
    F=W[p+"_fc1_w"]
    remaining=np.setdiff1d(np.arange(128),np.r_[onF,offF])
    active=np.r_[onC,freeC]
    merit=F[:,onC].sum(1)/np.maximum(np.linalg.norm(F[:,active],axis=1),1e-12)
    add=remaining[np.argsort(merit[remaining])[-extra:]]
    onF=np.sort(np.r_[onF,add])
    freeF=np.setdiff1d(remaining,add)
    print(p,"conv on/off/free",len(onC),len(offC),len(freeC),
          "fc on/off/free",len(onF),len(offF),len(freeF))
    print("extra affine fc1",add,"weight merits",merit[add])
    print("suppressed fc1",offF)
    for name,ids in [("onC",onC),("offC",offC),("freeC",freeC),("onF",onF),("offF",offF),("freeF",freeF)]:
        config[p+"_"+name]=ids
    O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    U=helmert(8,full=False).T
    Fhead=U.T @ O[:,onF] @ F[onF]
    T=np.vstack([F[freeF],Fhead])
    C=W[p+"_conv6_w"][onC].reshape(len(onC),-1)
    M=T[:,onC]@C
    scales=np.r_[np.linalg.norm(O[:,freeF],axis=0),np.ones(7)]
    all_M.append(M); all_sc.append(scales); all_C.append(C)
M=np.vstack(all_M); sc=np.concatenate(all_sc); C=np.vstack(all_C)
rank=128-sum(len(config[p+"_freeC"]) for p in ["A","B"])
print("Shared conv6 basis rank",rank,"fc1 units",len(M))
S=W["base_conv5_w"].reshape(128,-1)
Q=S@S.T
Q+=0.10*np.trace(Q)/128*np.eye(128)
ev,V=np.linalg.eigh(Q)
root=(V*np.sqrt(ev))@V.T
def transform(K,Q):
    return np.einsum("oik,ij->ojk",K.reshape(-1,128,7),Q).reshape(-1,896)
Mw=sc[:,None]*M
for metric,R in [("identity",np.eye(128)),("conv5_weight_gram",root)]:
    a=C.mean(0); a=a/np.linalg.norm(transform(a[None],R))
    Mt=transform(Mw,R); at=transform(a[None],R)[0]
    residual=Mt-(Mt@at)[:,None]*at
    s=np.linalg.svd(residual,compute_uv=False)
    err=np.sqrt(np.sum(s[rank-1:]**2))
    print(metric,"singular values",s[::8],
          "tail norm",err,"relative",err/np.linalg.norm(Mt))
np.savez("/work/merge_partition.npz",**config)
print("Saved weight-derived partition.")
