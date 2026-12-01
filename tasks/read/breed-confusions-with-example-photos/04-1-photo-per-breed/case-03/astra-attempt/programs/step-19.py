# WHY: Aggregate measured probabilities, inspect species-centered weight geometry, and prepare fixed image transformations; no network runs here.
import numpy as np
import json
from scipy.special import softmax
from scipy.ndimage import zoom, rotate

z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,17)])
q = softmax(z.astype(np.float64), axis=-1).reshape(16,2,8,8)
for name, ids in [
    ("original + flip", [0]),
    ("translations", list(range(1,9))),
    ("56px crops", list(range(9,14))),
    ("exposure", [14,15]),
    ("all mild views", list(range(16)))
]:
    a = q[ids].mean(axis=(0,1))
    print(name, "\n", np.round(a, 3), "\nargmax", a.argmax(axis=1).tolist())
np.save("/work/mild_probabilities.npy", q)

for name, a in [
    ("fc2", np.asarray(W["fc2_w"])),
    ("fc2_fc1", np.asarray(W["fc2_w"]) @ np.asarray(W["fc1_w"]))
]:
    for group in [[0,1,3,5], [2,4,6,7]]:
        v = a[group] - a[group].mean(axis=0)
        c = (v @ v.T) / np.outer(np.linalg.norm(v,axis=1), np.linalg.norm(v,axis=1))
        print(name, "centered group", group, "\n", np.round(c,3))

p = np.load("/work/photos.npy")
rgb = (p + 2) / 4
bank = []
for gamma in [0.65, 1.5]:
    bank.append((f"gamma_{gamma}", 4 * rgb**gamma - 2))
mean = p.mean(axis=(1,2,3), keepdims=True)
for contrast in [0.7, 1.3]:
    bank.append((f"contrast_{contrast}", np.clip(mean + contrast*(p-mean), -2,2)))
luma = (p * np.array([0.299,0.587,0.114],dtype=np.float32)[None,:,None,None]).sum(axis=1,keepdims=True)
bank.append(("grayscale", np.repeat(luma,3,axis=1)))
for side in [56,48,40]:
    a = zoom(p, (1,1,side/64,side/64), order=1, prefilter=False)
    pad = (64-side)//2
    bank.append((f"shrink_{side}", np.pad(a,((0,0),(0,0),(pad,pad),(pad,pad)),mode="reflect")))
for angle in [-10,10]:
    bank.append((f"rotate_{angle}", rotate(p,angle,axes=(2,3),reshape=False,order=1,mode="reflect",prefilter=False)))
for y,x in [(0,0),(0,16),(16,0),(16,16),(8,8)]:
    a = zoom(p[:,:,y:y+48,x:x+48],(1,1,64/48,64/48),order=1,prefilter=False)
    bank.append((f"crop48_{y}_{x}",a))
manifest=[]
for i,(name,a) in enumerate(bank):
    path=f"/work/extended_{i:02d}.npy"
    np.save(path,np.concatenate([a,a[:,:,:,::-1]],axis=0).astype(np.float32))
    manifest.append({"file":path,"transform":name})
with open("/work/extended_manifest.json","w") as f:
    json.dump(manifest,f)
print("Fixed extended bank:",manifest)
