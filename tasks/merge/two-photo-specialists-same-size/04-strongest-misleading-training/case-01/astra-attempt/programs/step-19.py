# WHY: Optimize channel allocation using only weight-space approximation costs, never EXECUTE results.
import numpy as np
from scipy.linalg import helmert, eigvalsh
from pathlib import Path
W=np.load("/work/source_weights.npz");sets=np.load("/work/design_sets.npz")
Q=helmert(8,full=False).T
rec=[];total=0
for p in ["A","B"]:
    n1,l1=sets[p+"_N1"],sets[p+"_L1"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@C[:,l1]@W[p+"_fc1_w"][l1]])
    rw=np.r_[np.maximum(np.linalg.norm(C[:,n1],axis=0),.05),np.ones(7)]
    l6=sets[p+"_L6"];n6=sets[p+"_N6"]
    T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),-1)
    rec.append(dict(p=p,U=U,rw=rw,n6=n6,T=T,start=total))
    total+=len(U)
shared=np.intersect1d(sets["A_N6"],sets["B_N6"])
union=np.union1d(sets["A_N6"],sets["B_N6"])
Tbase=np.vstack([r["rw"][:,None]*r["T"] for r in rec])
corrections={};costs={};groupcosts={}
for i in shared:
    masses=np.array([np.sum((r["rw"]*r["U"][:,i])**2) for r in rec])
    al=masses/masses.sum()
    filt=[W[r["p"]+"_conv6_w"][i].reshape(-1) for r in rec]
    bias=np.array([W[r["p"]+"_conv6_b"][i] for r in rec])
    mean=al@np.stack(filt);mb=al@bias
    correction=np.zeros_like(Tbase);gc=[]
    for j,r in enumerate(rec):
        dv=filt[j]-mean;db=bias[j]-mb
        rr=slice(r["start"],r["start"]+len(r["U"]))
        correction[rr]=.5*(r["rw"]*r["U"][:,i])[:,None]*dv[None,:]
        gc.append(.25*masses[j]*(np.dot(dv,dv)+db*db))
    corrections[int(i)]=correction
    costs[int(i)]=sum(gc);groupcosts[int(i)]=gc
T=Tbase+sum(corrections.values())
base_rank=127-len(union)
def tailcost(T,rank):
    vals=eigvalsh(T@T.T,check_finite=False)
    return float(np.maximum(vals[:len(vals)-rank],0).sum()) if rank<len(vals) else 0.
remaining=set(map(int,shared));removed=[];history=[]
for step in range(len(shared)+1):
    rank=base_rank-len(removed)
    mergecost=sum(costs[i] for i in remaining)
    tail=tailcost(T,rank)
    obj=mergecost+tail
    history.append((obj,tuple(removed),mergecost,tail,rank))
    print("unshared",len(removed),"rank",rank,"merge cost",round(mergecost,6),
          "affine tail",round(tail,6),"total",round(obj,6))
    if not remaining or rank<=1:break
    cand=[]
    for i in sorted(remaining):
        newtail=tailcost(T-corrections[i],rank-1)
        cand.append((mergecost-costs[i]+newtail,i))
    _,i=min(cand)
    removed.append(i);remaining.remove(i);T=T-corrections[i]
best=min(history,key=lambda v:v[0])
print("BEST",best)
print("highest initial merge costs",sorted(costs.items(),key=lambda kv:-kv[1])[:20])
np.savez("/work/allocation.npz",unshared=np.array(best[1],dtype=int),
         objective=np.array(best[0]),initial_objective=np.array(history[0][0]),
         history=np.array([[x[0],len(x[1]),x[2],x[3],x[4]] for x in history]))
Path("/work/initial_merge.npz").write_bytes(Path("/work/answer.npz").read_bytes())
