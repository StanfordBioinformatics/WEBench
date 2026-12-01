# WHY: Analyze measured probabilities and prepare a predetermined symmetric augmentation grid; no network is run or fitted.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=150)
L=np.stack([
    np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (1,2)]),
    np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in (3,4)])
])
P=softmax(L,axis=-1)
print("Original means:\n",P[0].reshape(8,4,8).mean(axis=1))
print("Mirrored means:\n",P[1].reshape(8,4,8).mean(axis=1))
print("Equal-view means:\n",P.mean(axis=0).reshape(8,4,8).mean(axis=1))
print("Equal-view winners:",P.mean(axis=0).reshape(8,4,8).mean(axis=1).argmax(axis=1))
photos=np.load("/work/photos.npy")
manifest=[]
v=0
for dy,dx in [(-4,-4),(-4,4),(4,-4),(4,4),(-4,0),(4,0),(0,-4),(0,4)]:
    for flip in (False,True):
        x=photos[:,:,:,::-1] if flip else photos
        padded=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="reflect")
        x=padded[:,:,4+dy:68+dy,4+dx:68+dx].copy()
        for half in range(2):
            path=f"/work/shift_{v:02d}_{half}.npy"
            np.save(path,x[half*16:(half+1)*16])
            manifest.append({"view":v,"dy":dy,"dx":dx,"flip":flip,"half":half,"file":path})
        v+=1
with open("/work/shift_manifest.json","w") as f: json.dump(manifest,f)
print("Prepared",v,"translated views per photograph.")
