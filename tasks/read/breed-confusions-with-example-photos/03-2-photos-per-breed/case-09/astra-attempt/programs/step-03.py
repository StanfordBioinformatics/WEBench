# WHY: Prepare a predetermined augmentation panel and summarize EXECUTE outputs; no network computation occurs here.
import numpy as np, json
from scipy.ndimage import map_coordinates, rotate
from scipy.special import softmax
x = np.load("/work/photos.npy")
views = [("original", x), ("horizontal_flip", x[:,:,:,::-1])]
def pair(name, y):
    views.append((name, np.asarray(y, dtype=np.float32)))
    views.append((name+"_flip", np.asarray(y[:,:,:,::-1], dtype=np.float32)))
def shift(y, dy, dx):
    iy = np.clip(np.arange(64)-dy, 0, 63)
    ix = np.clip(np.arange(64)-dx, 0, 63)
    return y[:,:,iy,:][:,:,:,ix]
def crop_resize(y, top, left, size):
    yy, xx = np.meshgrid(np.linspace(top, top+size-1,64), np.linspace(left,left+size-1,64), indexing="ij")
    return np.array([[map_coordinates(c, [yy,xx], order=1, mode="nearest") for c in im] for im in y], dtype=np.float32)
for dy, dx in [(-3,0),(3,0),(0,-3),(0,3),(-3,-3),(-3,3),(3,-3),(3,3)]:
    pair(f"shift_{dy}_{dx}", shift(x,dy,dx))
for size in [60,56,52,48]:
    pair(f"center_crop_{size}", crop_resize(x,(64-size)//2,(64-size)//2,size))
for top,left in [(0,0),(0,8),(8,0),(8,8)]:
    pair(f"corner_crop_56_{top}_{left}",crop_resize(x,top,left,56))
pixels=(x+2)/4
mean=pixels.mean(axis=(1,2,3),keepdims=True)
for factor in [0.85,1.15]:
    pair(f"contrast_{factor}",4*np.clip(mean+factor*(pixels-mean),0,1)-2)
for factor in [0.85,1.15]:
    pair(f"brightness_{factor}",4*np.clip(factor*pixels,0,1)-2)
for angle in [-8,8]:
    pair(f"rotation_{angle}",rotate(x,angle,axes=(2,3),reshape=False,order=1,mode="nearest"))
gray=(pixels*np.array([.299,.587,.114])[None,:,None,None]).sum(axis=1,keepdims=True)
for factor in [.75,1.25]:
    pair(f"saturation_{factor}",4*np.clip(gray+factor*(pixels-gray),0,1)-2)
assert len(views)==50
manifest={}
for i,(name,arr) in enumerate(views,1):
    np.save(f"/work/view_{i:02d}.npy",np.ascontiguousarray(arr,dtype=np.float32))
    manifest[str(i)]=name
with open("/work/views.json","w") as f:
    json.dump(manifest,f,indent=2)
r=np.load("/work/pass_1.npz")
print("Result keys:",r.files)
logits=r[r.files[0]]
p=softmax(logits,axis=-1)
np.set_printoptions(precision=3,suppress=True)
print("Original probabilities, each photograph:")
print(p)
print("Original probabilities, mean by breed:")
print(p.reshape(8,2,8).mean(axis=1))
print("View schedule:",manifest)
