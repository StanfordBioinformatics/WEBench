# WHY: Construct a fixed merged network by weight-only pruning and block-diagonal packing; generate diagnostic inputs without running networks.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter
D=np.load("/work/weight_diagnostics.npz")
ans={}
for layer in range(1,6):
    for suffix in ["w","b"]:
        name=f"conv{layer}_{suffix}"
        ans[name]=np.array(W["base_"+name],dtype=np.float64,copy=True)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
masks={}
for z,p in enumerate(["A","B"]):
    c=np.sort(np.argsort(D[p+"_conv6_colnorm"])[-64:])
    h=np.sort(np.argsort(D[p+"_fc1_residual"])[-64:])
    cs=np.arange(z*64,(z+1)*64)
    hs=np.arange(z*64,(z+1)*64)
    os=np.arange(z*8,(z+1)*8)
    ans["conv6_w"][cs]=W[p+"_conv6_w"][c]
    ans["conv6_b"][cs]=W[p+"_conv6_b"][c]
    ans["fc1_w"][np.ix_(hs,cs)]=W[p+"_fc1_w"][np.ix_(h,c)]
    ans["fc1_b"][hs]=W[p+"_fc1_b"][h]
    ans["fc2_w"][np.ix_(os,hs)]=W[p+"_fc2_w"][:,h]
    ans["fc2_b"][os]=W[p+"_fc2_b"]
    masks[p+"_conv6"]=c
    masks[p+"_fc1"]=h
    print(p,"conv6 indices",c.tolist())
    print(p,"fc1 indices",h.tolist())
np.savez("/work/answer.npz",**ans)
np.savez("/work/packing_indices.npz",**masks)
print("Saved answer; SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

rng=np.random.default_rng(104729)
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.full((3,64,64),-1.5))
images.append(np.full((3,64,64),1.5))
images.append(rng.uniform(-2,2,size=(3,64,64)))
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
for k in range(6):
    x=np.zeros((3,64,64))
    for sigma,scale in [(0,0.12),(1,0.2),(3,0.35),(8,0.55)]:
        noise=rng.normal(size=x.shape)
        if sigma:
            noise=gaussian_filter(noise,sigma=(0,sigma,sigma))
        noise/=np.std(noise,axis=(1,2),keepdims=True)
        x+=scale*noise
    x+=rng.uniform(-.7,.7,size=(3,1,1))
    if k%2:
        blob=np.exp(-((xx-rng.uniform(-.4,.4))**2+(yy-rng.uniform(-.4,.4))**2)/.3)
        x+=rng.uniform(-1,1,size=(3,1,1))*blob
    images.append(np.clip(x,-2,2))
np.save("/work/diagnostic_images.npy",np.array(images,dtype=np.float64))
np.save("/work/diagnostic_first.npy",np.array(images[:5],dtype=np.float64))
np.save("/work/diagnostic_second.npy",np.array(images[5:],dtype=np.float64))
print("Saved ten synthetic diagnostic inputs, not photographs or training data.")
print("Max parameter magnitude",max(float(np.max(np.abs(a))) for a in ans.values()))
