# WHY: Compile the stated projection-and-coalescing design, optimizing only distances between supplied weight vectors.
import numpy as np
from scipy.linalg import block_diag
from pathlib import Path

parts=np.load("/work/structural_partition.npz")
C=np.concatenate([np.c_[W[p+"_conv6_w"].reshape(128,-1),W[p+"_conv6_b"]] for p in ("A","B")])
F=block_diag(W["A_fc1_w"],W["B_fc1_w"])
fb=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
O=block_diag(*[W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True) for p in ("A","B")])
ob=np.r_[W["A_fc2_b"]-W["A_fc2_b"].mean(),W["B_fc2_b"]-W["B_fc2_b"].mean()]

def joint(key):
    return np.r_[parts["A_"+key],128+parts["B_"+key]]
cf,cc,cd=joint("cfree"),joint("ccommon"),joint("cdead")
hf,hc,hd=joint("hfree"),joint("hcommon"),joint("hdead")

# A coordinate change derived entirely from BASE weights, used only as a weight-distance metric.
base_sum=W["base_conv6_w"].reshape(128,-1).sum(1)
mu=float(-base_sum@W["base_conv6_b"]/(base_sum@base_sum))
CM=C.copy()
CM[:,-1]+=mu*CM[:,:-1].sum(1)

def weighted_cluster(X, importance, k, seed=0):
    importance=np.maximum(importance,1e-12)
    best=None
    for restart in range(64):
        rng=np.random.default_rng(seed+restart)
        ids=[int(rng.choice(len(X),p=importance/importance.sum()))]
        mind=np.sum((X-X[ids[0]])**2,axis=1)
        while len(ids)<k:
            prob=importance*mind
            if prob.sum()==0:
                ids.append(next(i for i in range(len(X)) if i not in ids))
            else:
                ids.append(int(rng.choice(len(X),p=prob/prob.sum())))
            mind=np.minimum(mind,np.sum((X-X[ids[-1]])**2,axis=1))
        centers=X[ids].copy()
        old=None
        for it in range(150):
            dist=np.maximum((X*X).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*X@centers.T,0)
            labels=dist.argmin(1)
            if old is not None and np.array_equal(labels,old): break
            old=labels.copy()
            for j in range(k):
                ix=np.flatnonzero(labels==j)
                if len(ix):
                    centers[j]=np.average(X[ix],axis=0,weights=importance[ix])
                else:
                    a=int(np.argmax(importance*dist.min(1)))
                    centers[j]=X[a]
                    labels[a]=j
        dist=np.sum((X-centers[labels])**2,axis=1)
        score=float(importance@dist)
        if len(np.unique(labels))==k and (best is None or score<best[0]):
            best=(score,labels.copy())
    return best

def coalesce(X, metric, Y, free, common, width, importance, seed):
    k=width-len(free)
    score,labels=weighted_cluster(metric[common],importance[common],k,seed)
    Z=np.zeros((width,X.shape[1]),dtype=np.float64)
    T=np.zeros((len(X),width),dtype=np.float64)
    Z[:len(free)]=X[free]
    T[free,np.arange(len(free))]=1.
    memberships=[]
    for j in range(k):
        ix=common[labels==j]
        Z[len(free)+j]=np.average(X[ix],axis=0,weights=importance[ix])
        T[ix,len(free)+j]=1.
        memberships.append(ix)
    return Z,Y@T,T,score,memberships

# Downstream norms are weight-derived saliency, not measured activations.
himportance=np.linalg.norm(O,axis=0)
cimportance=np.linalg.norm(himportance[:,None]*F,axis=0)
CZ,FZ,CT,closs,cgroups=coalesce(C,CM,F,cf,cc,128,cimportance,8100)
H=np.c_[FZ,fb]
Himportance=np.linalg.norm(O,axis=0)
HZ,OZ,HT,hloss,hgroups=coalesce(H,H,O,hf,hc,128,Himportance,9200)

ans={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=CZ[:,:-1].reshape(128,128,7,1)
ans["conv6_b"]=CZ[:,-1]
ans["fc1_w"]=HZ[:,:-1]
ans["fc1_b"]=HZ[:,-1]
ans["fc2_w"]=OZ
ans["fc2_b"]=ob
np.savez("/work/answer.npz",**ans)
np.savez("/work/coalescing_maps.npz",conv6_map=CT,fc1_map=HT,conv6_parameters=CZ,fc1_parameters=HZ)
print("mu from BASE weight relation:",mu)
print("conv6: individual",len(cf),"removed",len(cd),"common representatives",128-len(cf),"weight objective",closs)
print("fc1: individual",len(hf),"removed",len(hd),"common representatives",128-len(hf),"weight objective",hloss)
print("conv6 cluster sizes",[len(g) for g in cgroups])
print("fc1 cluster sizes",[len(g) for g in hgroups])
print("maximum submitted magnitude",max(np.abs(a).max() for a in ans.values()))
print("Wrote /work/answer.npz")
