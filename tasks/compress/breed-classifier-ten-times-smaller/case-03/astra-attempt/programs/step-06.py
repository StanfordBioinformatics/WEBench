# WHY: Construct the candidate by optimizing only source-kernel and bias reconstruction.
# The optimization never evaluates a source or candidate network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from pathlib import Path
sys.path.insert(0,"/work")
from weight_compression import feature_matrix,dc_factor

code=r'''
def normalize_prototypes(k,b,occ,dc_weight,bias_weight):
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    n=np.maximum(np.linalg.norm(f,axis=1),1e-12)
    return k/n[:,None,None,None],b/n

def merge_layer(k,b,nout,importance,occ,separable,seed=0,
                restarts=24,iterations=60,dc_weight=2.,bias_weight=1.):
    n=len(k)
    if nout==n:
        if separable:
            dw,pw=dc_factor(k,occ,importance)
            approx=pw*dw[:,0][None,:,:,:]
        else:
            dw=pw=None; approx=k.copy()
        e=np.eye(n)
        return approx,b.copy(),e,dw,pw,{}
    rng=np.random.default_rng(seed)
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    fn=np.sum(f*f,axis=1)
    total=np.sum(importance*fn)
    best=None
    for run in range(restarts):
        # Positive-ray k-means++ in coefficient space.
        seeds=[]
        costs=fn.copy()
        for q in range(nout):
            probs=importance*np.maximum(costs,0)
            if probs.sum()<1e-20:
                left=np.setdiff1d(np.arange(n),seeds)
                ix=int(rng.choice(left))
            else:
                ix=int(rng.choice(n,p=probs/probs.sum()))
            seeds.append(ix)
            v=f[ix]
            d=np.maximum(f@v,0)
            costs=np.minimum(costs,fn-d*d/max(v@v,1e-24))
            costs[seeds]=0.
        ck,cb=normalize_prototypes(k[seeds].copy(),b[seeds].copy(),
                                  occ,dc_weight,bias_weight)
        last_loss=np.inf
        stale=0
        for it in range(iterations):
            cf=feature_matrix(ck,cb,occ,dc_weight,bias_weight)
            cn=np.sum(cf*cf,axis=1)
            dots=np.maximum(f@cf.T,0.)
            cost=fn[:,None]-dots*dots/np.maximum(cn[None,:],1e-24)
            labels=np.argmin(cost,axis=1)
            scale=dots[np.arange(n),labels]/np.maximum(cn[labels],1e-24)
            # Keep every prototype occupied, without looking at behavior.
            counts=np.bincount(labels,minlength=nout)
            for empty in np.where(counts==0)[0]:
                residual=importance*cost[np.arange(n),labels]
                residual[counts[labels]<=1]=-np.inf
                ix=int(np.argmax(residual))
                counts[labels[ix]]-=1
                labels[ix]=empty; counts[empty]+=1
                scale[ix]=max(np.sqrt(fn[ix]),1e-6)
            denom=np.bincount(labels,weights=importance*scale*scale,minlength=nout)
            nk=np.zeros((nout,)+k.shape[1:]); nb=np.zeros(nout)
            for c in range(nout):
                idx=np.where(labels==c)[0]
                weights=importance[idx]*scale[idx]
                nk[c]=np.einsum('o,oihw->ihw',weights,k[idx])/max(denom[c],1e-24)
                nb[c]=weights@b[idx]/max(denom[c],1e-24)
            if separable:
                dw,pw=dc_factor(nk,occ,denom)
                nk=pw*dw[:,0][None,:,:,:]
            else:
                dw=pw=None
            # The current map is a one-positive-entry-per-row ReLU-compatible map.
            ef=scale[:,None]*feature_matrix(nk,nb,occ,dc_weight,bias_weight)[labels]
            loss=float(np.sum(importance[:,None]*(f-ef)**2))
            if best is None or loss<best[0]:
                e=np.zeros((n,nout))
                e[np.arange(n),labels]=scale
                best=(loss,nk.copy(),nb.copy(),e,
                      None if dw is None else dw.copy(),
                      None if pw is None else pw.copy(),
                      labels.copy())
            ck,cb=normalize_prototypes(nk,nb,occ,dc_weight,bias_weight)
            if abs(last_loss-loss)<1e-9*max(total,1):
                stale+=1
            else: stale=0
            last_loss=loss
            if stale>=5: break
    loss,ck,cb,e,dw,pw,labels=best
    stats={"relative_error":float(np.sqrt(loss/total)),
           "cluster_sizes":np.bincount(labels,minlength=nout).tolist(),
           "scale_range":[float(e.max(1).min()),float(e.max(1).max())]}
    return ck,cb,e,dw,pw,stats
'''
with open("/work/weight_compression.py","a") as f: f.write("\n"+code)
exec(code)

z=np.load("/work/source_weights.npz")
g=np.load("/work/geometry.npz")
widths=[16,32,48,96,96,128]
answer={}; maps={}; deltas={}; diag={}
prev_e=np.eye(3); prev_delta=np.zeros(3)
for j,nout in enumerate(widths):
    original=g[f"k{j}"]
    occ=g[f"o{j}"]
    importance=g[f"importance{j}"]
    k=np.einsum('oihw,ij->ojhw',original,prev_e,optimize=True)
    dc=(original*occ[None,None]).sum((2,3))
    # Translation commutes exactly with max pooling; do not scale the offset by 1.6.
    offset_gain=1.6 if j==3 else 1.
    b=z[f"conv{j+1}_b"]+dc@prev_delta/offset_gain
    ck,cb,e,dw,pw,stats=merge_layer(k,b,nout,importance,occ,j>0,
                                  seed=801+j,restarts=32,iterations=70)
    residual_bias=b-e@cb
    delta=.5*residual_bias
    if j==0:
        answer["stem_w"]=ck
        answer["stem_b"]=cb
    else:
        answer[f"dw{j}_w"]=dw
        answer[f"dw{j}_b"]=np.zeros(dw.shape[0])
        answer[f"pw{j}_w"]=pw
        answer[f"pw{j}_b"]=cb
    a=feature_matrix(k,b,occ)
    aa=feature_matrix(np.einsum('or,rihw->oihw',e,ck),e@cb,occ)
    rel=np.sqrt(np.sum(importance[:,None]*(a-aa)**2)/np.sum(importance[:,None]*a*a))
    print("Layer",j+1,"relative coefficient error",round(float(rel),5),
          "bias residual norm",round(float(np.linalg.norm(residual_bias)),5),
          "stats",stats,flush=True)
    maps[f"e{j}"]=e
    deltas[f"d{j}"]=delta
    diag[f"k{j}"]=ck; diag[f"b{j}"]=cb
    prev_e=e; prev_delta=delta
answer["fc_w"]=g["head"]@prev_e
answer["fc_b"]=g["head_b"]+g["head"]@prev_delta
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/channel_maps.npz",**maps,**deltas,**diag)
print("Saved tensors:",len(answer),"numbers:",sum(a.size for a in answer.values()))
print("All finite:",all(np.isfinite(a).all() for a in answer.values()))
