# WHY: Summarize EXECUTE measurements and prepare predetermined image-scale checks; no network computation or fitting occurs.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=5,suppress=True,linewidth=150)
L=np.stack([np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                            for k in (2*v+1,2*v+2)]) for v in range(18)])
P=softmax(L,axis=-1)
Q=P.mean(axis=0).reshape(8,4,8)
S=Q.mean(axis=1)
np.save("/work/probabilities_18views.npy",P)
np.savez("/work/answer.npz",S=S.astype(np.float64))
print("Grid means:\n",S)
print("Grid winners:",S.argmax(axis=1))
print("Per-photo grid means for Basset Hound:\n",Q[0])
print("Per-photo grid means for Ragdoll:\n",Q[6])
photos=np.load("/work/photos.npy")
manifest=[]
for ci,size in enumerate((60,56,52)):
    t=np.linspace((64-size)/2,(64+size)/2-1,64)
    a=np.floor(t).astype(int)
    b=np.minimum(a+1,63)
    w=t-a
    y=photos[:,:,a,:]*(1-w)[None,None,:,None]+photos[:,:,b,:]*w[None,None,:,None]
    x=y[:,:,:,a]*(1-w)[None,None,None,:]+y[:,:,:,b]*w[None,None,None,:]
    for flip in (False,True):
        v=2*ci+int(flip)
        view=x[:,:,:,::-1] if flip else x
        for half in range(2):
            path=f"/work/crop_{v:02d}_{half}.npy"
            np.save(path,view[16*half:16*(half+1)].copy())
            manifest.append({"view":v,"size":size,"flip":flip,"half":half,"file":path})
with open("/work/crop_manifest.json","w") as f: json.dump(manifest,f)
print("Prepared six fixed crop views per photograph.")
