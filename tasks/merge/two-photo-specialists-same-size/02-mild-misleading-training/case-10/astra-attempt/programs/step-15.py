# WHY: Build the structural merge from weight-only masks, with algebraic seven-contrast affine encoding.
import numpy as np
m=np.load("/work/packing_metadata.npz")
s=np.load("/work/structural_masks.npz")
from scipy.cluster.hierarchy import linkage,fcluster

ans={k[5:]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
for name,shape in [("conv6_w",(128,128,7,1)),("conv6_b",(128,)),
                   ("attn_q",(128,)),("fc1_w",(128,128)),("fc1_b",(128,)),
                   ("fc2_w",(16,128)),("fc2_b",(16,))]:
    ans[name]=np.zeros(shape,dtype=np.float64)
metadata={}
for gi,p in enumerate(["A","B"]):
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    labs=fcluster(linkage(D,method="ward"),9,criterion="maxclust")
    compact=max([np.where(labs==j)[0] for j in np.unique(labs)],key=len)
    mu=D[compact].mean(0)
    se=D[compact].std(0,ddof=1)/np.sqrt(len(compact))
    carriers=np.where(mu>2*se)[0]
    rest=np.setdiff1d(np.arange(128),carriers)
    keep6=np.sort(np.r_[carriers,rest[np.argsort(m[p+"_priority6"][rest])[-(64-len(carriers)):]]])
    N=s[p+"_nonlinear"]; L=s[p+"_linear"]; dropped=s[p+"_dropped"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    cb=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    cidx=np.arange(64*gi,64*(gi+1))
    nidx=np.arange(64*gi,64*gi+57)
    lidx=np.arange(64*gi+57,64*(gi+1))
    rows=np.arange(8*gi,8*(gi+1))
    ans["conv6_w"][cidx]=W[p+"_conv6_w"][keep6]
    ans["conv6_b"][cidx]=W[p+"_conv6_b"][keep6]
    ans["fc1_w"][np.ix_(nidx,cidx)]=W[p+"_fc1_w"][np.ix_(N,keep6)]
    ans["fc1_b"][nidx]=W[p+"_fc1_b"][N]
    ans["fc2_w"][np.ix_(rows,nidx)]=C[:,N]
    affine_w=C[:,L]@W[p+"_fc1_w"][np.ix_(L,keep6)]
    affine_b=C[:,L]@W[p+"_fc1_b"][L]+cb
    contrast_w=affine_w[:7]-affine_w[7]
    contrast_b=affine_b[:7]-affine_b[7]
    # For every g in [0,256]^64, these preactivations are at least 1.
    shift=1.0+256*np.maximum(-contrast_w,0).sum(1)+np.maximum(-contrast_b,0)
    ans["fc1_w"][np.ix_(lidx,cidx)]=contrast_w
    ans["fc1_b"][lidx]=contrast_b+shift
    ans["fc2_w"][np.ix_(rows[:7],lidx)]=np.eye(7)
    ans["fc2_b"][rows[:7]]=-shift
    metadata[p+"_keep6"]=keep6
    metadata[p+"_nonlinear"]=N
    metadata[p+"_linear"]=L
    metadata[p+"_dropped"]=dropped
    metadata[p+"_carriers"]=carriers
    metadata[p+"_shift"]=shift
    print(p,"protected carriers",carriers.tolist())
    print("conv6 changes from initial mask: added",np.setdiff1d(keep6,m[p+"_keep6"]).tolist(),
          "removed",np.setdiff1d(m[p+"_keep6"],keep6).tolist())
    print("counts conv6/nonlinear/linear/dropped",len(keep6),len(N),len(L),len(dropped))
    print("affine shifts",np.round(shift,3))
    # Verify the stated box bound algebraically, not by evaluating any examples.
    lower=contrast_b+shift-256*np.maximum(-contrast_w,0).sum(1)
    assert np.min(lower)>=1-1e-10
for k,v in ans.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/structural_merge.npz",**ans)
np.savez("/work/answer.npz",**ans)
np.savez("/work/structural_merge_metadata.npz",**metadata)
print("Wrote answer.npz; maximum magnitude",max(np.max(np.abs(v)) for v in ans.values()))
