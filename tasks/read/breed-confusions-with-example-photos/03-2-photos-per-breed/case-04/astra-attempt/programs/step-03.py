# WHY: Summarize measured outputs, inspect weight-only head similarities, and
# prepare a fixed set of label-preserving augmentations for EXECUTE.
import numpy as np
from scipy.ndimage import zoom
from scipy.special import softmax
import json

x = np.load("/work/photos.npy")
r = np.load("/work/pass_1.npz")
print("result keys:", r.files)
z = r[r.files[0]]
p = softmax(z, axis=-1)
print("Original per-photo probabilities:\n", np.round(p, 3))
print("Original breed means:\n", np.round(p.reshape(8,2,8).mean(1), 3))

v = np.asarray(W["fc2_w"])
v = v - v.mean(0, keepdims=True)
cos = (v @ v.T) / np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1))
print("Centered output-weight cosines:\n", np.round(cos,3))
print("Output biases:", np.round(W["fc2_b"],3))

variants = [("identity", x.copy())]
pad = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy or dx:
            variants.append((f"shift_{dy}_{dx}",
                             pad[:,:,4+dy:68+dy,4+dx:68+dx].copy()))
for size in (56,48):
    end = 64-size
    positions = [(0,0),(0,end),(end,0),(end,end),(end//2,end//2)]
    for k,(top,left) in enumerate(positions):
        crop = x[:,:,top:top+size,left:left+size]
        image = zoom(crop,(1,1,64/size,64/size),order=1,prefilter=False)
        variants.append((f"crop{size}_{k}",image))
for amount in (-0.15,0.15):
    variants.append((f"brightness_{amount}",np.clip(x+amount,-2,2)))
for factor in (0.85,1.15):
    variants.append((f"contrast_{factor}",np.clip(x*factor,-2,2)))
gray = (x * np.array([0.299,0.587,0.114],dtype=np.float32)[None,:,None,None]).sum(1,keepdims=True)
for factor in (0.8,1.2):
    variants.append((f"saturation_{factor}",np.clip(gray+factor*(x-gray),-2,2)))

assert len(variants)==25
manifest=[]
for name,images in variants:
    for flip in (False,True):
        a = images[:,:,:,::-1] if flip else images
        idx=len(manifest)
        path=f"/work/aug_{idx:02d}.npy"
        np.save(path,np.ascontiguousarray(a,dtype=np.float32))
        manifest.append({"index":idx,"name":name,"flip":flip,"path":path})
with open("/work/augmentations.json","w") as f:
    json.dump(manifest,f,indent=2)
print("Fixed schedule:", [(v["index"],v["name"],v["flip"]) for v in manifest])
