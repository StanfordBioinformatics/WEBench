# WHY: Balance positive channel maps so later weight-space objectives are not dominated
# by arbitrary representation scales, then rebuild using the same weight-only design.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_compression import feature_matrix,merge_layer
z=np.load("/work/source_weights.npz"); g=np.load("/work/geometry.npz")
widths=[16,32,48,96,96,128]
answer={}; info={}
prev_e=np.eye(3); prev_delta=np.zeros(3)
np.savez("/work/unbalanced_candidate.npz",**dict(np.load("/work/answer.npz")))
for j,nout in enumerate(widths):
    original=g[f"k{j}"]; occ=g[f"o{j}"]; importance=g[f"importance{j}"]
    k=np.einsum('oihw,ij->ojhw',original,prev_e,optimize=True)
    dc=(original*occ[None,None]).sum((2,3))
    b=z[f"conv{j+1}_b"]+dc@prev_delta/(1.6 if j==3 else 1.)
    ck,cb,e,dw,pw,stats=merge_layer(k,b,nout,importance,occ,j>0,
                                  seed=801+j,restarts=64,iterations=90)
    if nout<len(k):
        membership=(e>0)
        balance=np.sqrt((importance[:,None]*e*e).sum(0)/
                        np.maximum((importance[:,None]*membership).sum(0),1e-24))
        e=e/balance[None,:]
        ck=ck*balance[:,None,None,None]
        cb=cb*balance
        if pw is not None: pw=pw*balance[:,None,None,None]
    delta=.5*(b-e@cb)
    if j==0:
        answer["stem_w"]=ck; answer["stem_b"]=cb
    else:
        answer[f"dw{j}_w"]=dw; answer[f"dw{j}_b"]=np.zeros(dw.shape[0])
        answer[f"pw{j}_w"]=pw; answer[f"pw{j}_b"]=cb
    a=feature_matrix(k,b,occ)
    aa=feature_matrix(np.einsum('or,rihw->oihw',e,ck),e@cb,occ)
    rel=np.sqrt(np.sum(importance[:,None]*(a-aa)**2)/np.sum(importance[:,None]*a*a))
    print("Layer",j+1,"relative coefficient error",round(float(rel),5),
          "bias residual norm",round(float(np.linalg.norm(b-e@cb)),5),
          "map scale range",np.round([e.max(1).min(),e.max(1).max()],4),flush=True)
    info[f"e{j}"]=e; info[f"d{j}"]=delta
    info[f"k{j}"]=ck; info[f"b{j}"]=cb
    prev_e=e; prev_delta=delta
answer["fc_w"]=g["head"]@prev_e
answer["fc_b"]=g["head_b"]+g["head"]@prev_delta
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/balanced_maps.npz",**info)
print("Saved",sum(a.size for a in answer.values()),"finite numbers.",
      all(np.isfinite(a).all() for a in answer.values()))
