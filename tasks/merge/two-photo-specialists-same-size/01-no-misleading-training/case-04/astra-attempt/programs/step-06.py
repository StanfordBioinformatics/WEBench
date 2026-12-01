# WHY: Build the fixed weight-only packed merge and create procedural inputs solely for subsequent EXECUTE diagnostics.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter
scores=np.load("/work/weight_scores.npz")
ans={}
for k in range(1,6):
    for t in ("w","b"):
        ans[f"conv{k}_{t}"]=np.array(W[f"base_conv{k}_{t}"],dtype=np.float64,copy=True)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
indices={}
for i,p in enumerate(("A","B")):
    ci=np.sort(np.argsort(scores[p+"_convscore"],kind="stable")[-64:])
    hi=np.sort(np.argsort(scores[p+"_fcscore"],kind="stable")[-64:])
    csl=slice(i*64,(i+1)*64); hsl=csl; osl=slice(i*8,(i+1)*8)
    ans["conv6_w"][csl]=W[p+"_conv6_w"][ci]
    ans["conv6_b"][csl]=W[p+"_conv6_b"][ci]
    ans["fc1_w"][hsl,csl]=W[p+"_fc1_w"][np.ix_(hi,ci)]
    ans["fc1_b"][hsl]=W[p+"_fc1_b"][hi]
    ans["fc2_w"][osl,hsl]=W[p+"_fc2_w"][:,hi]
    ans["fc2_b"][osl]=W[p+"_fc2_b"]
    indices[p+"_conv6"]=ci.tolist(); indices[p+"_fc1"]=hi.tolist()
    print(p,"retained conv6",ci.tolist())
    print(p,"retained fc1",hi.tolist())
np.savez("/work/answer.npz",**ans)
with open("/work/packing_indices.json","w") as f: json.dump(indices,f,indent=2)
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

rng=np.random.default_rng(830173)
imgs=[]
yy,xx=np.mgrid[:64,:64]/63.0
for k in range(40):
    if k<5:
        img=np.full((3,64,64),(-1.5+0.75*k),dtype=np.float64)
    else:
        img=np.zeros((3,64,64))
        for sig,amp in ((0,.15),(.7,.25),(2,.35),(5,.45),(12,.6)):
            z=rng.standard_normal((3,64,64))
            if sig: z=gaussian_filter(z,(0,sig,sig),mode="reflect")
            z=z/(z.std(axis=(1,2),keepdims=True)+1e-12)
            img+=amp*z
        gray=img.mean(0,keepdims=True)
        img=(.75*gray+.25*img) if k%3 else img
        img+=rng.uniform(-.45,.45,(3,1,1))
        if k%4==0:
            mask=((xx-rng.uniform(.3,.7))**2/rng.uniform(.03,.16)
                 +(yy-rng.uniform(.3,.7))**2/rng.uniform(.04,.2)<1)
            img+=rng.uniform(-.9,.9,(3,1,1))*mask
        if k%5==0:
            theta=rng.uniform(0,np.pi)
            stripes=np.sin((xx*np.cos(theta)+yy*np.sin(theta))*rng.uniform(15,75))
            img+=.6*stripes
        img=np.clip(img,-2,2)
    imgs.append(img)
imgs=np.array(imgs,dtype=np.float64)
np.save("/work/diagnostic_images.npy",imgs)
for j in range(8):
    np.save(f"/work/diagnostic_batch{j}.npy",imgs[j*5:(j+1)*5])
print("Diagnostic inputs",imgs.shape,"range",imgs.min(),imgs.max())
print("Schema entries",len(ans),"largest weight magnitude",max(np.max(np.abs(x)) for x in ans.values()))
