# WHY: Correct coalesced outgoing matrices by regularized least squares between weight products only; no behavioral targets are used.
import numpy as np
from scipy.linalg import block_diag
import shutil

shutil.copyfile("/work/answer.npz","/work/coalesced.npz")
ans={k:v.copy() for k,v in np.load("/work/coalesced.npz").items()}
maps=np.load("/work/coalescing_maps.npz")
parts=np.load("/work/structural_partition.npz")
def joint(key): return np.r_[parts["A_"+key],128+parts["B_"+key]]
cc,cf=joint("ccommon"),joint("cfree")
hc,hf=joint("hcommon"),joint("hfree")
C=np.concatenate([np.c_[W[p+"_conv6_w"].reshape(128,-1),W[p+"_conv6_b"]] for p in ("A","B")])
F=block_diag(W["A_fc1_w"],W["B_fc1_w"])
fb=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
O=block_diag(*[W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True) for p in ("A","B")])
CT=maps["conv6_map"]
HT=maps["fc1_map"]
CZ=maps["conv6_parameters"]
bs=W["base_conv6_w"].reshape(128,-1).sum(1)
mu=float(-bs@W["base_conv6_b"]/(bs@bs))
CM=C.copy(); CM[:,-1]+=mu*CM[:,:-1].sum(1)
CZM=CZ.copy(); CZM[:,-1]+=mu*CZM[:,:-1].sum(1)

def correct(X,Y,Z,T,common,start):
    labels=np.argmax(T[common],axis=1)
    lam=float(np.mean(np.sum((X[common]-Z[labels])**2,axis=1)))
    P=Y@T
    zz=Z[start:]
    target=Y[:,common]@X[common]
    old=P[:,start:]
    error=target-old@zz
    delta=np.linalg.solve(zz@zz.T+max(lam,1e-8)*np.eye(len(zz)),(error@zz.T).T).T
    P[:,start:]+=delta
    print("lambda",lam,"product residual before/after",
          np.linalg.norm(error),np.linalg.norm(target-P[:,start:]@zz),
          "correction norm",np.linalg.norm(delta))
    return P

FZ=correct(CM,F,CZM,CT,cc,len(cf))
H=np.c_[FZ,fb]
# Keep the already weight-selected head clusters; update their weighted centroids algebraically.
importance=np.linalg.norm(O,axis=0)
HS=np.zeros_like(HT)
for j in range(128):
    ix=np.flatnonzero(HT[:,j])
    if len(ix)==1:
        HS[ix,j]=1.
    else:
        HS[ix,j]=importance[ix]/importance[ix].sum()
HZ=HS.T@H
OZ=correct(H,O,HZ,HT,hc,len(hf))

ans["fc1_w"]=HZ[:,:-1]
ans["fc1_b"]=HZ[:,-1]
ans["fc2_w"]=OZ
np.savez("/work/answer.npz",**ans)
np.savez("/work/corrected_internal.npz",FZ=FZ,H=H,HZ=HZ,OZ=OZ)
print("Wrote the weight-corrected design to /work/answer.npz.")
print("Maximum magnitude",max(np.max(np.abs(v)) for v in ans.values()))
