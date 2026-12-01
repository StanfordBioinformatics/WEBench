# WHY: Summarize measured logits and prepare a fixed, non-adaptive set of photo transformations.
import numpy as np, json
from scipy.special import softmax
from scipy.ndimage import map_coordinates

zfile = np.load("/work/pass_1.npz")
print("Result keys:", zfile.files)
z = zfile["source__outputs"]
p = softmax(z.astype(np.float64), axis=1)
np.set_printoptions(precision=3, suppress=True)
print("Per-photo probabilities:\n", p)
print("Per-breed mean probabilities:\n", p.reshape(8,2,8).mean(axis=1))

x = np.load("/work/photos.npy")
manifest = [{"pass":1, "family":"original", "description":"original", "path":"/work/photos.npy"}]
def save(a, family, description):
    k = len(manifest) + 1
    path = f"/work/view_{k:02d}.npy"
    np.save(path, np.ascontiguousarray(a, dtype=np.float32))
    manifest.append({"pass":k, "family":family, "description":description, "path":path})
def resize(a, size):
    h,w = a.shape[-2:]
    yy = np.clip((np.arange(size)+0.5)*h/size-0.5, 0, h-1)
    xx = np.clip((np.arange(size)+0.5)*w/size-0.5, 0, w-1)
    gy,gx = np.meshgrid(yy,xx,indexing="ij")
    return np.stack([np.stack([map_coordinates(c,[gy,gx],order=1,mode="nearest")
                              for c in im]) for im in a])
def pair(a, family, description):
    save(a, family, description)
    save(a[...,::-1], family, description+"; horizontal flip")

save(x[...,::-1], "original", "horizontal flip")
pad = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4),(-4,-4),(-4,4),(4,-4),(4,4)]:
    a = pad[:,:,4-dy:68-dy,4-dx:68-dx]
    pair(a, "shift", f"reflect-padded shift dy={dy}, dx={dx}")
for size in [56,48]:
    d = 64-size
    for top,left in [(d//2,d//2),(0,0),(0,d),(d,0),(d,d)]:
        a = resize(x[:,:,top:top+size,left:left+size],64)
        pair(a, f"crop{size}", f"{size}x{size} crop top={top}, left={left}")
for contrast,brightness in [(0.85,-0.16),(0.85,0.16),(1.15,-0.16),(1.15,0.16)]:
    a = np.clip(contrast*x+brightness,-2,2)
    pair(a,"lighting",f"contrast={contrast}, brightness={brightness}")
for size in [56,48]:
    a = resize(x,size)
    d = (64-size)//2
    a = np.pad(a,((0,0),(0,0),(d,d),(d,d)),mode="reflect")
    pair(a,"shrink",f"resize to {size}x{size}, reflect-pad")
assert len(manifest)==50
with open("/work/views.json","w") as f:
    json.dump(manifest,f,indent=2)
print("Prepared",len(manifest)-1,"fixed additional views; each contains all 16 photographs.")
print("Next:",manifest[1])
