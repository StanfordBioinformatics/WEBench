# WHY: Construct the fixed-width merge from weight-only rankings and prepare synthetic diagnostic inputs without running any network.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter
answer={}
for k in range(1,6):
    for s in ("w","b"):
        answer[f"conv{k}_{s}"]=np.array(W[f"base_conv{k}_{s}"],dtype=np.float64,copy=True)
answer["attn_q"]=np.array(W["base_attn_q"],dtype=np.float64,copy=True)
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
mapping={}
for n,p in enumerate(("A","B")):
    scores=np.load("/work/"+p+"_final_scores.npz")
    ci=np.sort(np.argsort(-scores["conv6"],kind="stable")[:64])
    hi=np.sort(np.argsort(-scores["fc1_weighted"],kind="stable")[:64])
    sl=slice(n*64,(n+1)*64)
    ol=slice(n*8,(n+1)*8)
    answer["conv6_w"][sl]=W[p+"_conv6_w"][ci]
    answer["conv6_b"][sl]=W[p+"_conv6_b"][ci]
    answer["fc1_w"][sl,sl]=W[p+"_fc1_w"][np.ix_(hi,ci)]
    answer["fc1_b"][sl]=W[p+"_fc1_b"][hi]
    answer["fc2_w"][ol,sl]=W[p+"_fc2_w"][:,hi]
    mapping[p]={"conv6":ci.tolist(),"fc1":hi.tolist()}
    print(p,"retained conv6",ci)
    print(p,"retained fc1",hi)
np.savez("/work/answer.npz",**answer)
with open("/work/packing_map.json","w") as f: json.dump(mapping,f)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
with open("/work/frozen_answer.sha256","w") as f:f.write(digest)
print("Answer SHA256:",digest)
print("All float64/finite:",all(a.dtype==np.float64 and np.isfinite(a).all() for a in answer.values()),
      "maximum magnitude:",max(float(np.abs(a).max()) for a in answer.values()))

# Diagnostic images: neutral, fine noise, smooth colour texture, and multiscale texture.
rng=np.random.default_rng(20260919)
images=np.zeros((4,3,64,64),dtype=np.float64)
images[1]=rng.uniform(-2,2,size=(3,64,64))
for i,sigmas in ((2,[5.0]),(3,[0.7,2.0,7.0,15.0])):
    field=np.zeros((3,64,64))
    for sigma in sigmas:
        term=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
        term=term/(term.std(axis=(1,2),keepdims=True)+1e-12)
        field+=term/len(sigmas)
    images[i]=np.clip(field*0.85+rng.uniform(-0.35,0.35,size=(3,1,1)),-2,2)
np.save("/work/diagnostic_images.npy",images)
print("Diagnostic inputs:",images.shape,"range",images.min(),images.max())
