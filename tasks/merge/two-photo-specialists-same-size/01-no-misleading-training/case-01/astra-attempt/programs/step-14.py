# WHY: Build the final block-separated merge using supplied weights only; no diagnostic results enter the construction.
import numpy as np
ans={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
maps={}
for j,tag in enumerate(["A","B"]):
    c=W[tag+"_conv6_w"].reshape(128,-1)
    delta=c-W["base_conv6_w"].reshape(128,-1)
    shifts=delta.sum(1)
    conv_score=shifts/np.linalg.norm(c,axis=1)
    positive=np.sort(shifts[shifts>0])
    gap=int(np.argmax(np.diff(positive)))
    cutoff=(positive[gap]+positive[gap+1])/2
    carrier=np.where(shifts>cutoff,shifts,0.)
    carrier/=np.linalg.norm(carrier)
    fc_score=W[tag+"_fc1_w"]@carrier
    ci=np.sort(np.argsort(conv_score,kind="stable")[-64:])
    hi=np.sort(np.argsort(fc_score,kind="stable")[-64:])
    block=slice(j*64,(j+1)*64)
    rows=slice(j*8,(j+1)*8)
    ans["conv6_w"][block]=W[tag+"_conv6_w"][ci]
    ans["conv6_b"][block]=W[tag+"_conv6_b"][ci]
    ans["fc1_w"][block,block]=W[tag+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][block]=W[tag+"_fc1_b"][hi]
    ans["fc2_w"][rows,block]=W[tag+"_fc2_w"][:,hi]
    maps[tag+"_conv6"]=ci
    maps[tag+"_fc1"]=hi
    maps[tag+"_carrier"]=np.where(carrier>0)[0]
    maps[tag+"_conv_score"]=conv_score
    maps[tag+"_fc_score"]=fc_score
    print(tag,"carrier cutoff",cutoff,"carrier coordinates",maps[tag+"_carrier"])
    print("conv6 kept",ci)
    print("fc1 kept",hi)
    d=W[tag+"_fc1_w"]-W["base_fc1_w"]
    r=d-d.mean(1,keepdims=True)
    print("retained fc1 nonuniform adaptation energy",np.sum(r[hi]**2)/np.sum(r**2))
    print("largest omitted fc1 residual norm",np.linalg.norm(r,axis=1)[np.setdiff1d(np.arange(128),hi)].max())
for k,a in ans.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_maps.npz",**maps)
images=np.load("/work/diagnostic_images.npy")
np.save("/work/diagnostic_middle4.npy",images[4:8])
np.save("/work/diagnostic_last3.npy",images[8:11])
print("Final weight-only design saved to /work/answer.npz.")
