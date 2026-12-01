# WHY: Build a fixed-width merge by weight-only subnetwork selection and exact block packing.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
out={k[5:]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
out["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
out["conv6_b"]=np.zeros(128,dtype=np.float64)
out["fc1_w"]=np.zeros((128,128),dtype=np.float64)
out["fc1_b"]=np.zeros(128,dtype=np.float64)
out["fc2_w"]=np.zeros((16,128),dtype=np.float64)
out["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
plan={}
for t,s in enumerate(["A","B"]):
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    hscore=np.sum(df*df,axis=1)+db*db
    hi=np.sort(np.argsort(hscore)[-64:])
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    cscore=np.sum(df[hi]**2,axis=0)+np.sum(np.maximum(dc,0)**2,axis=1)
    ci=np.sort(np.argsort(cscore)[-64:])
    sl=slice(64*t,64*(t+1))
    ol=slice(8*t,8*(t+1))
    out["conv6_w"][sl]=W[s+"_conv6_w"][ci]
    out["conv6_b"][sl]=W[s+"_conv6_b"][ci]
    out["fc1_w"][sl,sl]=W[s+"_fc1_w"][np.ix_(hi,ci)]
    out["fc1_b"][sl]=W[s+"_fc1_b"][hi]
    out["fc2_w"][ol,sl]=W[s+"_fc2_w"][:,hi]
    plan[s+"_conv6"]=ci
    plan[s+"_fc1"]=hi
    plan[s+"_cscore"]=cscore
    plan[s+"_hscore"]=hscore
    print(s,"conv6 kept",ci)
    print(s,"fc1 kept",hi)
    print(s,"conv6 score boundary",np.sort(cscore)[55:73])
    print(s,"fc1 score boundary",np.sort(hscore)[55:73])
    print(s,"retained fc1 drift energy",hscore[hi].sum()/hscore.sum())
np.savez("/work/block_plan.npz",**plan)
np.savez("/work/block_merge.npz",**out)
np.savez("/work/answer.npz",**out)
print("Saved block_merge.npz and answer.npz")
