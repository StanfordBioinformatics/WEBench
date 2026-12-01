# WHY: Preserve the common inactive face of jointly suppression-shifted units using a fixed weight-derived rule.
import numpy as np
from pathlib import Path
from scipy.linalg import helmert
W=np.load("/work/source_weights.npz");S=np.load("/work/design_sets.npz")
D=np.load("/work/final_weight_design.npz");CL=np.load("/work/weight_clusters.npz")
ALG=np.load("/work/final_algebra.npz")
A={k:v.copy() for k,v in np.load("/work/answer.npz").items()}
Path("/work/symmetric_merge.npz").write_bytes(Path("/work/answer.npz").read_bytes())
negative={}
for p in ["A","B"]:
    dw=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    labels=CL[p+"_conv6_k3"]
    fractions=[np.mean(dw[labels==j].mean(axis=0)>0) for j in range(3)]
    negative[p]=set(map(int,np.where(labels==int(np.argmin(fractions)))[0]))
zero_correction=sorted(set(map(int,D["shared"])) & negative["A"] & negative["B"])
print("shared indices using common-inactive-region preservation",zero_correction)
unshared=set(map(int,D["unshared"]))
channels=[]
for i in range(128):
    ps=tuple(p for p in ["A","B"] if i in S[p+"_N6"])
    if not ps:continue
    if len(ps)==2 and i in unshared:
        channels.extend([(i,(p,)) for p in ps])
    else:channels.append((i,ps))
cmap={(p,i):j for j,(i,ps) in enumerate(channels) for p in ps}
Q=helmert(8,full=False).T
T=ALG["T"].copy();rw=ALG["rw"].copy()
lr=ALG["linear_fc1_rows"].astype(int)
F=A["fc1_w"][:127].copy();b=A["fc1_b"][:127].copy()
F[lr]-=A["fc1_w"][127];b[lr]-=A["fc1_b"][127]
offset=0
for p in ["A","B"]:
    n1,l1=S[p+"_N1"],S[p+"_L1"]
    C2=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@C2[:,l1]@W[p+"_fc1_w"][l1]])
    sl=slice(offset,offset+len(U))
    for i in zero_correction:
        j=cmap[(p,i)]
        T[sl]-=.5*U[:,i,None]*(W[p+"_conv6_w"][i].reshape(1,-1)-A["conv6_w"][j].reshape(1,-1))
        b[sl]-=.5*U[:,i]*(W[p+"_conv6_b"][i]-A["conv6_b"][j])
    offset+=len(U)
LG,LR=D["LG"],D["LR"]
def transform(X):
    return np.einsum("mck,cd,ke->mde",X.reshape(-1,128,7),LG,LR,optimize=True).reshape(-1,896)
weighted=rw[:,None]*transform(T)
u,s,v=np.linalg.svd(weighted,full_matrices=False)
rank=int(D["rank"]);n=len(channels)
C=(u[:,:rank]*s[:rank])/rw[:,None]
V=np.einsum("mde,dc,ek->mck",v[:rank].reshape(rank,128,7),
            np.linalg.inv(LG),np.linalg.inv(LR),optimize=True).reshape(rank,896)
assert np.max(np.abs(transform(V)-v[:rank]))<1e-10
carrier6=np.maximum(0.,-V.min(axis=0))
A["conv6_w"][n:127]=(V+carrier6).reshape(rank,128,7,1)
A["conv6_w"][127]=carrier6.reshape(128,7,1)
F[:,n:127]=C;F[:,127]=-C.sum(axis=1)
carrier1=np.maximum(0.,-F[lr].min(axis=0))
carrier1b=max(0.,float(-b[lr].min()))
F[lr]+=carrier1;b[lr]+=carrier1b
A["fc1_w"][:127]=F;A["fc1_b"][:127]=b
A["fc1_w"][127]=carrier1;A["fc1_b"][127]=carrier1b
assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6 for x in A.values())
assert A["conv6_w"][n:].min()>=0
assert A["fc1_w"][np.r_[lr,127]].min()>=0 and A["fc1_b"][np.r_[lr,127]].min()>=0
np.savez("/work/answer.npz",**A)
np.savez("/work/submitted_algebra.npz",T=T,Tapprox=C@V,rw=rw,
         zero_correction=np.array(zero_correction),rank=np.array(rank))
print("wrote final /work/answer.npz")
print("metric affine residual",np.linalg.norm(rw[:,None]*transform(T-C@V))/np.linalg.norm(weighted))
print("max weight",max(np.max(np.abs(x)) for x in A.values()))
