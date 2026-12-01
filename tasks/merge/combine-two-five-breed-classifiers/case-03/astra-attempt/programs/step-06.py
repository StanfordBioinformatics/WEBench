# WHY: Implement a weight-only merge using filter geometry, downstream weight salience, and ReLU-compatible positive rescaling.
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import block_diag

LAYERS=("c1","c2","c3")
def spatial_metric(h,w,length):
    p=np.array([(i,j) for i in range(h) for j in range(w)],float)
    d=np.linalg.norm(p[:,None]-p[None,:],axis=2)
    return np.exp(-d/length) if length>0 else np.eye(h*w)

def metric_matrix(ch,h,w,length):
    return block_diag(np.kron(ch,spatial_metric(h,w,length)),np.ones((1,1)))

def inner(x,y,M):
    return x@M@y.T

def cluster_filters(X, M, importance, k):
    norms=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",X,M,X),1e-20))
    U=X/norms[:,None]
    weights=importance*norms**2
    n=len(X)
    for inds in (np.arange(n//2),np.arange(n//2,n)):
        weights[inds]/=weights[inds].sum()
    # Weighted spherical agglomeration, followed by deterministic refinement.
    V=U*weights[:,None]
    members=[[i] for i in range(n)]
    while len(V)>k:
        gram=V@M@V.T
        lengths=np.sqrt(np.maximum(np.diag(gram),0))
        merged=np.sqrt(np.maximum(lengths[:,None]**2+lengths[None,:]**2+2*gram,0))
        cost=lengths[:,None]+lengths[None,:]-merged
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j: i,j=j,i
        V[i]+=V[j]
        members[i]+=members[j]
        V=np.delete(V,j,axis=0)
        members.pop(j)
    C=V/np.sqrt(np.einsum("ij,jk,ik->i",V,M,V))[:,None]
    ass=np.empty(n,int)
    for j,inds in enumerate(members): ass[inds]=j
    for it in range(50):
        sim=U@M@C.T
        new=sim.argmax(1)
        # Retain a representative for each otherwise-empty cluster.
        for j in range(k):
            if not np.any(new==j):
                eligible=np.flatnonzero(ass==j)
                new[eligible[np.argmax(sim[eligible,j])]]=j
        if np.array_equal(new,ass): break
        ass=new
        V=np.array([(weights[ass==j,None]*U[ass==j]).sum(0) for j in range(k)])
        C=V/np.sqrt(np.einsum("ij,jk,ik->i",V,M,V))[:,None]
    T=np.zeros((n,k)); T[np.arange(n),ass]=norms
    R=X-T@C
    err=np.einsum("ij,jk,ik->i",R,M,R)
    stats={"relative_error":float(np.sum(importance*err)/np.sum(importance*norms**2)),
           "cosine_quantiles":np.quantile((U@M@C.T)[np.arange(n),ass],[0,.25,.5,.75,1]).tolist(),
           "cluster_sizes":np.bincount(ass,minlength=k).tolist(),
           "source_relative_error":[float(np.sum(importance[a:b]*err[a:b])/
                 np.sum(importance[a:b]*norms[a:b]**2)) for a,b in ((0,n//2),(n//2,n))]}
    return C,T,stats

def source_info(S):
    active={}
    importance={}
    for s in "AB":
        active[s]=np.flatnonzero(np.linalg.norm(S[f"{s}_f1_W"],axis=1)>.9)
        head=S[f"{s}_f2_W"][:,active[s]]
        head=head-head.mean(0)
        downstream=(head*head).sum(0)
        fw=S[f"{s}_f1_W"][active[s]].reshape(len(active[s]),64,16)
        importance[s]={}
        importance[s]["c3"]=np.einsum("u,ucs->c",downstream,fw**2)
        for l,nextl in (("c2","c3"),("c1","c2")):
            importance[s][l]=np.einsum("o,oihw->i",importance[s][nextl],S[f"{s}_{nextl}_W"]**2)
    return active,importance

def build(S, lengths=(2.,1.5,.8), channel_identity=.25, rgb=.8):
    active,importance=source_info(S)
    out={}
    records=[]
    maps={}
    ch=(1-rgb)*np.eye(3)+rgb*np.ones((3,3))
    for li,(layer,k) in enumerate(zip(LAYERS,(16,32,64))):
        ws=[]
        for s in "AB":
            w=S[f"{s}_{layer}_W"].copy()
            if li: w=np.einsum("oihw,ij->ojhw",w,maps[s])
            ws.append(w)
        allw=np.concatenate(ws)
        allb=np.concatenate([S[f"{s}_{layer}_b"] for s in "AB"])
        X=np.column_stack([allw.reshape(len(allw),-1),allb])
        M=metric_matrix(ch,*allw.shape[2:],lengths[li])
        imp=np.concatenate([importance[s][layer] for s in "AB"])
        # Equal aggregate importance for the two source tasks.
        for inds in (slice(0,k),slice(k,2*k)):
            imp[inds]/=imp[inds].sum()
        C,T,stats=cluster_filters(X,M,imp,k)
        out[layer+"_W"]=C[:,:-1].reshape(k,*allw.shape[1:])
        out[layer+"_b"]=C[:,-1]
        maps={"A":T[:k],"B":T[k:]}
        G=np.clip(C@M@C.T,-1,1)
        # A PSD polynomial similarity of weight directions, not measured activations.
        P=.25+.5*G+.25*G*G
        ch=channel_identity*np.eye(k)+(1-channel_identity)*P
        records.append((layer,stats))
    fws=[]; fbs=[]
    out["f2_W"]=np.zeros((10,64)); out["f2_b"]=np.zeros(10)
    offset=0
    for si,s in enumerate("AB"):
        ids=active[s]
        fw=S[f"{s}_f1_W"][ids].reshape(len(ids),64,16)
        fws.append(np.einsum("uis,ij->ujs",fw,maps[s]).reshape(len(ids),1024))
        fbs.append(S[f"{s}_f1_b"][ids])
        h=S[f"{s}_f2_W"][:,ids].copy()
        b=S[f"{s}_f2_b"].copy()
        h-=h.mean(0); b-=b.mean()
        out["f2_W"][si*5:(si+1)*5,offset:offset+len(ids)]=h
        out["f2_b"][si*5:(si+1)*5]=b
        offset+=len(ids)
    assert offset==64
    out["f1_W"]=np.concatenate(fws); out["f1_b"]=np.concatenate(fbs)
    return out,records
'''
Path("/work/weight_merge.py").write_text(code)
import sys, json, numpy as np
sys.path.insert(0,"/work")
from weight_merge import build
S=np.load("/work/sources.npz")
out,records=build(S)
np.savez("/work/geometry_merge.npz",**out)
Path("/work/geometry_stats.json").write_text(json.dumps(records,indent=2))
for layer,stats in records:
    print(layer,stats)
print("candidate saved; no network has been run")
