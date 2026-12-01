# WHY: Build a fixed-width merge by weight-only movement pruning and exact
# branch packing. No EXECUTE data enter the selection or submitted weights.
import numpy as np
from scipy.stats import rankdata

ans={k[5:]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros_like(W["base_conv6_w"],dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
meta={}
for branch,p in enumerate(("A","B")):
    dc=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    df=W[p+"_fc1_w"]-W["base_fc1_w"]
    nonsuppression=dc.mean(axis=1)
    downstream=np.linalg.norm(df,axis=0)
    cscore=rankdata(nonsuppression,method="average")+rankdata(downstream,method="average")
    hscore=np.linalg.norm(df-df.mean(axis=1,keepdims=True),axis=1)
    # Stable deterministic tie-breaking, using index only.
    ci=np.sort(np.lexsort((np.arange(128),cscore))[-64:])
    hi=np.sort(np.lexsort((np.arange(128),hscore))[-64:])
    s=slice(branch*64,(branch+1)*64)
    r=slice(branch*8,(branch+1)*8)
    ans["conv6_w"][s]=W[p+"_conv6_w"][ci]
    ans["conv6_b"][s]=W[p+"_conv6_b"][ci]
    ans["fc1_w"][s,s]=W[p+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][s]=W[p+"_fc1_b"][hi]
    ans["fc2_w"][r,s]=W[p+"_fc2_w"][:,hi]
    ans["fc2_b"][r]=W[p+"_fc2_b"]
    meta[p+"_conv_indices"]=ci
    meta[p+"_fc_indices"]=hi
    meta[p+"_conv_score"]=cscore
    meta[p+"_fc_score"]=hscore
    print(p,"conv6 retained",ci)
    print(p,"fc1 retained",hi)
    print(p,"conv6 boundary scores",np.sort(cscore)[60:68])
    print(p,"fc1 boundary scores",np.sort(hscore)[60:68])
for k,v in ans.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**ans)
np.savez("/work/packing.npz",**meta)
print("Wrote /work/answer.npz:",len(ans),"tensors")
