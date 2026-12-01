# WHY: Optimize a fixed architecture-aware weight objective using exact pooling geometry and conv5 weight products.
import numpy as np
from scipy.linalg import helmert, eigvalsh
W=np.load("/work/source_weights.npz");sets=np.load("/work/design_sets.npz")
Q=helmert(8,full=False).T
# Exact vertical kernel-to-pooled-input-row incidence; no network input is evaluated.
H=np.array([[float(0 <= row-k+3 < 8) for row in range(8)] for k in range(7)])
R=H@H.T
R/=np.trace(R)/7
w5=W["base_conv5_w"].reshape(128,-1);b5=W["base_conv5_b"]
norm5=np.linalg.norm(w5,axis=1)
envelope=norm5+np.abs(b5)
G=w5@w5.T+np.outer(b5,b5)+np.outer(envelope,envelope)+np.diag(norm5**2+b5**2)
G/=np.trace(G)/128
LG=np.linalg.cholesky(G);LR=np.linalg.cholesky(R)
LD=np.diag(np.sqrt(np.diag(R)))
def transform(T,local=False):
    a=np.asarray(T).reshape(-1,128,7)
    return np.einsum("mck,cd,ke->mde",a,LG,LD if local else LR,optimize=True).reshape(-1,896)
print("pooling metric eigenvalues",np.linalg.eigvalsh(R))
print("channel metric eigenvalue range",np.linalg.eigvalsh(G)[[0,-1]])
rec=[];total=0
for p in ["A","B"]:
    n1,l1=sets[p+"_N1"],sets[p+"_L1"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@C[:,l1]@W[p+"_fc1_w"][l1]])
    rw=np.r_[np.maximum(np.linalg.norm(C[:,n1],axis=0),.05),np.ones(7)]
    l6=sets[p+"_L6"];n6=sets[p+"_N6"]
    T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),-1)
    rec.append(dict(p=p,U=U,rw=rw,n6=n6,T=T,start=total));total+=len(U)
shared=np.intersect1d(sets["A_N6"],sets["B_N6"])
union=np.union1d(sets["A_N6"],sets["B_N6"])
Tbase=transform(np.vstack([r["rw"][:,None]*r["T"] for r in rec]))
corrections={};costs={}
for i in shared:
    masses=np.array([np.sum((r["rw"]*r["U"][:,i])**2) for r in rec])
    al=masses/masses.sum()
    filt=np.stack([W[r["p"]+"_conv6_w"][i].reshape(-1) for r in rec])
    bias=np.array([W[r["p"]+"_conv6_b"][i] for r in rec])
    mean=al@filt;mb=al@bias
    correction=np.zeros((total,896));cost=0.
    for j,r in enumerate(rec):
        dv=filt[j]-mean;db=bias[j]-mb
        rr=slice(r["start"],r["start"]+len(r["U"]))
        correction[rr]=.5*(r["rw"]*r["U"][:,i])[:,None]*dv[None,:]
        weighted_delta=transform(dv[None,:],local=True)
        cost+=.25*masses[j]*(np.sum(weighted_delta**2)+db*db)
    corrections[int(i)]=transform(correction)
    costs[int(i)]=cost
T=Tbase+sum(corrections.values())
base_rank=127-len(union)
def tailcost(T,rank):
    vals=eigvalsh(T@T.T,check_finite=False)
    return float(np.maximum(vals[:len(vals)-rank],0).sum())
remaining=set(map(int,shared));removed=[];hist=[]
for step in range(len(shared)+1):
    rank=base_rank-len(removed)
    mc=sum(costs[i] for i in remaining);tc=tailcost(T,rank)
    hist.append((mc+tc,tuple(removed),mc,tc,rank))
    print("unshared",len(removed),"rank",rank,"merge",round(mc,6),"affine",round(tc,6),"total",round(mc+tc,6))
    if not remaining or rank<=1:break
    _,i=min((mc-costs[i]+tailcost(T-corrections[i],rank-1),i) for i in sorted(remaining))
    removed.append(i);remaining.remove(i);T-=corrections[i]
best=min(hist,key=lambda z:z[0])
print("BEST",best)
np.savez("/work/metric_allocation.npz",unshared=np.array(best[1],dtype=int),
         objective=np.array(best[0]),LG=LG,LR=LR,G=G,R=R,
         history=np.array([[v[0],len(v[1]),v[2],v[3],v[4]] for v in hist]))
