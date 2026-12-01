# WHY: Build the fixed 64+64 block-diagonal merge using only weight-change rankings.
import numpy as np
out={}
for k in ("conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
          "conv4_w","conv4_b","conv5_w","conv5_b"):
    out[k]=np.array(W["base_"+k],dtype=np.float64,copy=True)
out["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
out["conv6_b"]=np.zeros(128,dtype=np.float64)
out["attn_q"]=np.array(W["base_attn_q"],dtype=np.float64,copy=True)
out["fc1_w"]=np.zeros((128,128),dtype=np.float64)
out["fc1_b"]=np.zeros(128,dtype=np.float64)
out["fc2_w"]=np.zeros((16,128),dtype=np.float64)
out["fc2_b"]=np.zeros(16,dtype=np.float64)
meta={}
for t,p in enumerate(("A","B")):
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    conv_score=np.linalg.norm(d,axis=0)
    fc_score=np.linalg.norm(np.c_[d,W[p+"_fc1_b"]-W["base_fc1_b"]],axis=1)
    ci=np.sort(np.argsort(conv_score,kind="stable")[-64:])
    hi=np.sort(np.argsort(fc_score,kind="stable")[-64:])
    s=slice(64*t,64*(t+1))
    o=slice(8*t,8*(t+1))
    out["conv6_w"][s]=W[p+"_conv6_w"][ci]
    out["conv6_b"][s]=W[p+"_conv6_b"][ci]
    out["fc1_w"][s,s]=W[p+"_fc1_w"][np.ix_(hi,ci)]
    out["fc1_b"][s]=W[p+"_fc1_b"][hi]
    out["fc2_w"][o,s]=W[p+"_fc2_w"][:,hi]
    out["fc2_b"][o]=W[p+"_fc2_b"]
    meta[p+"_conv6_indices"]=ci
    meta[p+"_fc1_indices"]=hi
    meta[p+"_conv6_score"]=conv_score
    meta[p+"_fc1_score"]=fc_score
    print(p,"conv6",ci)
    print(p,"fc1",hi)
np.savez("/work/packing_metadata.npz",**meta)
np.savez("/work/answer.npz",**out)
print("Saved answer:",len(out),"tensors; maximum magnitude",max(np.max(np.abs(v)) for v in out.values()))
