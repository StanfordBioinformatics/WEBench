# WHY: Summarize direct measurements, inspect weight-only similarities, and predefine an augmentation bank without optimizing against network behavior.
import numpy as np
import scipy.ndimage as ndi
import json

p = np.load("/work/photos.npy")
r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = r["source__outputs"].astype(np.float64)
e = np.exp(z-z.max(axis=1,keepdims=True))
prob = e/e.sum(axis=1,keepdims=True)
print("Original/flip mean softmax:\n", np.round((prob[:8]+prob[8:])/2,4))
v = np.asarray(W["fc2_w"])
vn = v / np.linalg.norm(v,axis=1,keepdims=True)
print("Output-weight cosine similarities:\n", np.round(vn@vn.T,3))

def resize(a, n):
    coords = np.linspace(0,a.shape[-1]-1,n)
    yy,xx = np.meshgrid(coords,coords,indexing="ij")
    return np.stack([ndi.map_coordinates(c,[yy,xx],order=1,mode="nearest") for c in a])

views, meta = [], []
def add_pair(arr, family, desc):
    a = np.clip(np.asarray(arr,dtype=np.float32),-2,2)
    views.extend([a, a[:,:,:,::-1].copy()])
    meta.extend([{"family":family,"description":desc,"flip":False},
                 {"family":family,"description":desc,"flip":True}])

# Original views were already measured in pass 1.
for dy in (-4,0,4):
    for dx in (-4,0,4):
        if dy==0 and dx==0:
            continue
        padded = np.pad(p,((0,0),(0,0),(4,4),(4,4)),mode="reflect")
        a = padded[:,:,4+dy:68+dy,4+dx:68+dx]
        add_pair(a,"shift",f"dy={dy},dx={dx}")

for n in (56,48):
    d = 64-n
    for name,y,x in [("center",d//2,d//2),("TL",0,0),("TR",0,d),("BL",d,0),("BR",d,d)]:
        a = np.stack([resize(im[:,y:y+n,x:x+n],64) for im in p])
        add_pair(a,"crop",f"size={n},position={name}")

for n in (56,48):
    small = np.stack([resize(im,n) for im in p])
    d=(64-n)//2
    a=np.pad(small,((0,0),(0,0),(d,d),(d,d)),mode="reflect")
    add_pair(a,"zoom_out",f"size={n}")

for delta in (-0.2,0.2):
    add_pair(p+delta,"color",f"brightness_delta={delta}")
for factor in (0.8,1.2):
    add_pair(p*factor,"color",f"contrast={factor}")
gray=(0.299*p[:,0]+0.587*p[:,1]+0.114*p[:,2])[:,None]
for factor in (0.65,1.25):
    add_pair(gray+factor*(p-gray),"color",f"saturation={factor}")

for angle in (-12,-6,6,12):
    a=ndi.rotate(p,angle,axes=(-2,-1),reshape=False,order=1,mode="reflect",prefilter=False)
    add_pair(a,"rotation",f"angle={angle}")

assert len(views)==60
for k in range(30):
    np.save(f"/work/views_{k+1:02d}.npy",np.concatenate(views[2*k:2*k+2],axis=0))
with open("/work/view_metadata.json","w") as f:
    json.dump(meta,f,indent=2)
print("Prepared 30 batches; each contains a transformation of breeds 0..7 and its flip.")
for k in range(30):
    print(k+1,meta[2*k])
