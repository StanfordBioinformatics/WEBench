# WHY: Prepare a predetermined augmentation suite (no behavioral search), summarize
# measured logits, and inspect output-weight geometry without evaluating the network.
import numpy as np, json
from scipy.ndimage import zoom, shift, rotate
from scipy.special import softmax

zfile = np.load("/work/pass_1.npz")
print("Saved result keys:", zfile.files)
z = zfile[zfile.files[0]]
print("Original/flip mean probabilities:")
print(np.round(softmax(z, axis=-1).reshape(2,8,8).mean(axis=0), 3))

def cosine(a):
    a = np.asarray(a, dtype=np.float64)
    return (a @ a.T) / np.maximum(np.linalg.norm(a,axis=1)[:,None] *
                                 np.linalg.norm(a,axis=1)[None,:], 1e-30)
print("fc2 row cosine:")
print(np.round(cosine(W["fc2_w"]), 3))
print("fc2 @ fc1 row cosine (weight-only linear product):")
print(np.round(cosine(W["fc2_w"] @ W["fc1_w"]), 3))

x = np.load("/work/photos.npy")
suite = []
def add(name, a, group):
    a = np.clip(a, -2, 2).astype(np.float32)
    k = len(suite) + 1
    path = f"/work/aug_{k:02d}.npy"
    np.save(path, np.concatenate([a, a[:,:,:,::-1]], axis=0))
    suite.append(dict(id=k, name=name, group=group, path=path))
for size in [56,48,40,32]:
    d = 64-size
    for name, top, left in [
        ("center",d//2,d//2),("TL",0,0),("TR",0,d),("BL",d,0),("BR",d,d)]:
        a = zoom(x[:,:,top:top+size,left:left+size], (1,1,64/size,64/size),
                 order=1, prefilter=False)
        add(f"crop{size}_{name}", a, "crop" if size >= 48 else "tight_crop")
for dy,dx in [(-4,-4),(-4,0),(-4,4),(0,-4),(0,4),(4,-4),(4,0),(4,4),
              (-8,0),(8,0),(0,-8),(0,8)]:
    a = shift(x, (0,0,dy,dx), order=1, mode="reflect", prefilter=False)
    add(f"shift_{dy}_{dx}", a, "shift" if max(abs(dy),abs(dx)) == 4 else "large_shift")
for gain, offset in [(0.8,0),(1.2,0),(1, -0.25),(1,0.25)]:
    add(f"light_{gain}_{offset}", gain*x+offset, "light")
gray = np.sum(x*np.array([.299,.587,.114])[None,:,None,None],axis=1,keepdims=True)
for sat in [0,0.5,1.5]:
    add(f"saturation_{sat}", gray+sat*(x-gray), "gray" if sat == 0 else "color")
for size in [56,48]:
    a = zoom(x,(1,1,size/64,size/64),order=1,prefilter=False)
    pad=(64-size)//2
    a=np.pad(a,((0,0),(0,0),(pad,pad),(pad,pad)),mode="reflect")
    add(f"zoomout_{size}", a, "zoomout")
for angle in [-12,-6,6,12]:
    add(f"rotate_{angle}",rotate(x,angle,axes=(2,3),reshape=False,order=1,
                                mode="reflect",prefilter=False),"rotate")
for name, ys, xs in [("TL",slice(0,32),slice(0,32)),("TR",slice(0,32),slice(32,64)),
                     ("BL",slice(32,64),slice(0,32)),("BR",slice(32,64),slice(32,64))]:
    a=x.copy()
    a[:,:,ys,xs]=x.mean(axis=(2,3),keepdims=True)
    add("occlude_"+name,a,"occlusion")
with open("/work/augmentations.json","w") as f:
    json.dump(suite,f,indent=2)
print("Fixed augmentation suite:")
for item in suite:
    print(item["id"], item["name"], item["group"])
