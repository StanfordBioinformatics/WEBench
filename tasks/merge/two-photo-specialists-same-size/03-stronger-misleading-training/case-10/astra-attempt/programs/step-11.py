# WHY: Build measurement-only probes and fixed synthetic textures; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
Z=np.load("/work/source_weights.npz")
names=[k[5:] for k in Z.files if k.startswith("base_")]
for p in ["A","B"]:
    D={k:np.array(Z["base_"+k],dtype=np.float64) for k in names}
    for k in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        D[k]=np.array(Z[p+"_"+k],dtype=np.float64)
    D["fc1_b"]+=64.0
    D["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    D["fc2_b"]=np.zeros(16,dtype=np.float64)
    np.savez("/work/probe_"+p+".npz",**D)

rng=np.random.default_rng(202609)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
for i in range(64):
    gray=np.zeros((64,64))
    color=np.zeros((3,64,64))
    for scale in [0.6,1.4,3.2,7.0,15.0]:
        t=gaussian_filter(rng.normal(size=(64,64)),scale)
        t/=t.std()+1e-12
        gray+=rng.uniform(0.3,1.0)*t
        c=gaussian_filter(rng.normal(size=(3,64,64)),(0,scale,scale))
        c/=c.std(axis=(1,2),keepdims=True)+1e-12
        color+=0.25*c
    texture=gray[None]+color
    texture/=texture.std()+1e-12
    for _ in range(3):
        cx,cy=rng.uniform(-0.8,0.8,2)
        rx,ry=rng.uniform(0.15,0.8,2)
        shape=((xx-cx)/rx)**2+((yy-cy)/ry)**2
        mask=0.5*(1-np.tanh((shape-1)*rng.uniform(3,15)))
        texture+=rng.uniform(-0.8,0.8,size=(3,1,1))*mask
    texture*=rng.uniform(0.35,1.05)
    texture+=rng.uniform(-0.7,0.7,size=(3,1,1))
    images.append(np.clip(texture,-2,2))
images=np.asarray(images,dtype=np.float64)
np.save("/work/textures.npy",images)
for i in range(8):
    np.save(f"/work/textures_{i}.npy",images[8*i:8*i+8])
print("Saved two sign probes and eight fixed batches of eight textures.")
