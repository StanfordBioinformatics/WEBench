# WHY: Construct a fixed weight-only pruning-and-concatenation design, plus synthetic diagnostic images without fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
ans={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
maps={}
for j,tag in enumerate(["A","B"]):
    cd=(W[tag+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    cs=cd.sum(1)
    d=W[tag+"_fc1_w"]-W["base_fc1_w"]
    hs=np.linalg.norm(d-d.mean(1,keepdims=True),axis=1)
    ci=np.sort(np.argsort(cs,kind="stable")[-64:])
    hi=np.sort(np.argsort(hs,kind="stable")[-64:])
    s=slice(64*j,64*(j+1))
    ans["conv6_w"][s]=W[tag+"_conv6_w"][ci]
    ans["conv6_b"][s]=W[tag+"_conv6_b"][ci]
    ans["fc1_w"][s,s]=W[tag+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][s]=W[tag+"_fc1_b"][hi]
    ans["fc2_w"][8*j:8*(j+1),s]=W[tag+"_fc2_w"][:,hi]
    maps[tag+"_conv6"]=ci; maps[tag+"_fc1"]=hi
    print(tag,"conv6 kept",ci,"fc1 kept",hi)
np.savez("/work/weight_pruned.npz",**ans)
np.savez("/work/answer.npz",**ans)
np.savez("/work/pruning_maps.npz",**maps)
rng=np.random.default_rng(20260720)
images=[]
for sigma in [0.,0.7,1.5,3.,6.,10.,18.,30.]:
    z=rng.standard_normal((3,64,64))
    z=gaussian_filter(z,sigma=(0,sigma,sigma))
    z=z/(np.std(z)+1e-12)
    common=gaussian_filter(rng.standard_normal((64,64)),max(sigma,0.7))
    common/=np.std(common)+1e-12
    z=.65*common[None]+.35*z
    z+=rng.uniform(-.6,.6,(3,1,1))
    images.append(np.clip(z*1.2,-2,2))
images.extend([np.zeros((3,64,64)),np.ones((3,64,64)), -np.ones((3,64,64))])
np.save("/work/diagnostic_images.npy",np.array(images,dtype=np.float64))
np.save("/work/diagnostic_first4.npy",np.array(images[:4],dtype=np.float64))
print("Saved weight-only candidate and 11 diagnostic images.")
