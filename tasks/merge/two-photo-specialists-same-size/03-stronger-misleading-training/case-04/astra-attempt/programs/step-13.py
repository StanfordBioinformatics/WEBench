# WHY: Build the merged network by weight-only selection and algebraic affine folding.
import numpy as np
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_clusters.npz"); z=np.load("/work/geometry.npz")
masks={}
for s in ["A","B"]:
    r=z[s+"_fc1_delta_residual"]
    order=np.argsort(r)
    # Find the strongest relative separation within the central rank range.
    split_candidates=np.arange(50,90)
    ratios=r[order[split_candidates]]/r[order[split_candidates-1]]
    split=int(split_candidates[np.argmax(ratios)])
    structured=order[:split]
    C=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(axis=0,keepdims=True)
    out=np.linalg.norm(C,axis=0)
    margin=z[s+"_fc1_margin"]
    score=r*out/(1+margin**2)
    score[structured]=0
    nonlinear=np.sort(np.argsort(score)[-56:])
    rest=np.setdiff1d(np.arange(128),nonlinear)
    linear=rest[margin[rest]>=0]
    off=rest[margin[rest]<0]
    d1=w[s+"_fc1_w"]-w["base_fc1_w"]
    task=np.linalg.norm(d1[nonlinear]*out[nonlinear,None],axis=0)
    channel_score=task*(1-z[s+"_conv6_suppression"])
    centers=c[s+"_conv6_raw_centers"]; labels=c[s+"_conv6_raw_labels"]
    suppress_cluster=np.argmin(centers.sum(1))
    mandatory=np.where(labels!=suppress_cluster)[0]
    rem=np.setdiff1d(np.arange(128),mandatory)
    extra=rem[np.argsort(channel_score[rem])[-(64-len(mandatory)):]]
    keep=np.sort(np.r_[mandatory,extra])
    for name,arr in [("conv6_keep",keep),("fc1_nonlinear",nonlinear),
                     ("fc1_affine",linear),("fc1_off",off),("fc1_structured",structured)]:
        masks[s+"_"+name]=arr
    print(s,"structured split",split,"ratio",float(ratios.max()),
          "conv6",len(keep),"fc1 nonlinear/affine/off",len(nonlinear),len(linear),len(off))
    print(s,"conv6 kept",keep)
    print(s,"fc1 affine",linear,"off",off)

base={k[5:]:np.array(w[k],dtype=np.float64) for k in w.files if k.startswith("base_")}
answer={k:v.copy() for k,v in base.items()}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)

for n,s in enumerate(["A","B"]):
    keep=masks[s+"_conv6_keep"]
    nl=masks[s+"_fc1_nonlinear"]; lin=masks[s+"_fc1_affine"]
    cs=slice(n*64,(n+1)*64)
    hs=slice(n*64,n*64+56); ls=slice(n*64+56,(n+1)*64)
    os=slice(n*8,(n+1)*8)
    answer["conv6_w"][cs]=w[s+"_conv6_w"][keep]
    answer["conv6_b"][cs]=w[s+"_conv6_b"][keep]
    F=w[s+"_fc1_w"]; b=w[s+"_fc1_b"]
    C=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0,keepdims=True)
    cb=w[s+"_fc2_b"]-w[s+"_fc2_b"].mean()
    answer["fc1_w"][hs,cs]=F[np.ix_(nl,keep)]
    answer["fc1_b"][hs]=b[nl]
    answer["fc2_w"][os,hs]=C[:,nl]
    M=C[:,lin]@F[np.ix_(lin,keep)]
    d=C[:,lin]@b[lin]+cb
    positive_M=M-M.min(axis=0,keepdims=True)
    positive_d=d-d.min()
    answer["fc1_w"][ls,cs]=positive_M
    answer["fc1_b"][ls]=positive_d
    answer["fc2_w"][os,ls]=np.eye(8)
    assert positive_M.min()>=0 and positive_d.min()>=0
    contrast=np.eye(8)-np.ones((8,8))/8
    print(s,"affine contrast algebra residual",
          np.max(np.abs(contrast@(positive_M-M))),
          np.max(np.abs(contrast@(positive_d-d))))
    # Diagnostic companion: only conv6 pruning, with the full original fc1.
    probe={k:v.copy() for k,v in base.items()}
    probe["conv6_w"]=np.array(w[s+"_conv6_w"])
    probe["conv6_b"]=np.array(w[s+"_conv6_b"])
    drop=np.setdiff1d(np.arange(128),keep)
    probe["conv6_w"][drop]=0; probe["conv6_b"][drop]=0
    probe["fc1_w"]=np.array(F); probe["fc1_b"]=np.array(b)
    probe["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    probe["fc2_b"]=np.zeros(16,dtype=np.float64)
    probe["fc2_w"][os]=w[s+"_fc2_w"]; probe["fc2_b"][os]=w[s+"_fc2_b"]
    np.savez("/work/pruned_"+s+".npz",**probe)

for name,a in answer.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
np.savez("/work/final_masks.npz",**masks)
np.savez("/work/answer.npz",**answer)
print("Saved answer and diagnostic companions. Max weight:",max(np.max(np.abs(v)) for v in answer.values()))
