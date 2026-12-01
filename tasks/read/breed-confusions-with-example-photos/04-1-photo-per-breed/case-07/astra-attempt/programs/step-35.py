# WHY: Summarize EXECUTE outputs directly and prepare fixed photographic transformations; no model fitting or network computation occurs here.
import numpy as np
import scipy.ndimage as ndi
import json

meta=json.load(open("/work/view_metadata.json"))
all_probs=[]
families=[]
for n in range(1,32):
    z=np.load(f"/work/pass_{n}.npz")["source__outputs"].astype(np.float64).reshape(2,8,8)
    a=np.exp(z-z.max(axis=-1,keepdims=True))
    all_probs.append(a/a.sum(axis=-1,keepdims=True))
    families += ["original"]*2 if n==1 else [m["family"] for m in meta[2*(n-2):2*(n-1)]]
probs=np.concatenate(all_probs,axis=0)
np.save("/work/probabilities_bank1.npy",probs)
np.set_printoptions(precision=4,suppress=True)
for f in ["original","shift","crop","zoom_out","color","rotation"]:
    a=probs[np.array(families)==f].mean(axis=0)
    print("\nFamily:",f,"argmax:",a.argmax(axis=1))
    print(a)
print("\nAll-view mean:")
print(probs.mean(axis=0))
print("All-view top-unit counts:")
print(np.stack([np.bincount(probs[:,j].argmax(axis=1),minlength=8) for j in range(8)]))

p=np.load("/work/photos.npy")
rgb=(p+2)/4
views=[]; metadata=[]
def add(a,desc):
    a=np.clip(np.asarray(a,np.float32),-2,2)
    views.append(np.concatenate([a,a[:,:,:,::-1]],axis=0).copy())
    metadata.append(desc)

gray=(0.299*rgb[:,0]+0.587*rgb[:,1]+0.114*rgb[:,2])[:,None]
add(np.repeat(gray,3,axis=1)*4-2,"grayscale")
means=rgb.mean(axis=(-2,-1),keepdims=True)
gains=means.mean(axis=1,keepdims=True)/np.maximum(means,1e-6)
gains=np.clip(gains,0.75,1.3333333333)
for strength in (0.5,1.0):
    add(rgb*(1+strength*(gains-1))*4-2,f"gray-world white balance strength={strength}")
for gains3 in [(0.9,1.0,1.1),(1.1,1.0,0.9),(1.05,0.9,1.05),(0.95,1.1,0.95)]:
    add(rgb*np.array(gains3)[None,:,None,None]*4-2,f"channel gains={gains3}")
for gamma in (0.85,1.15):
    add(np.power(rgb,gamma)*4-2,f"gamma={gamma}")
for sigma in (0.5,0.85):
    add(ndi.gaussian_filter(p,sigma=(0,0,sigma,sigma),mode="reflect"),f"blur sigma={sigma}")
smooth=ndi.gaussian_filter(p,sigma=(0,0,0.7,0.7),mode="reflect")
add(p+0.5*(p-smooth),"unsharp mask sigma=0.7,amount=0.5")
for axis in ("horizontal","vertical"):
    for scale in (1.1,0.9):
        yy,xx=np.meshgrid(np.arange(64),np.arange(64),indexing="ij")
        xx=31.5+(xx-31.5)/(scale if axis=="horizontal" else 1)
        yy=31.5+(yy-31.5)/(scale if axis=="vertical" else 1)
        a=np.stack([np.stack([ndi.map_coordinates(c,[yy,xx],order=1,mode="reflect") for c in im]) for im in p])
        add(a,f"{axis} scale={scale}")
assert len(views)==16
for k,a in enumerate(views,1):
    np.save(f"/work/camera_{k:02d}.npy",a)
json.dump(metadata,open("/work/camera_metadata.json","w"),indent=2)
print("\nCamera bank:",list(enumerate(metadata,1)))
