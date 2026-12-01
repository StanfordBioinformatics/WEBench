# WHY: Summarize saved EXECUTE logits; this runs no network and fits no model or answer.
import numpy as np
from scipy.special import softmax
def readpass(i):
    d=np.load(f"/work/pass_{i}.npz")
    print("Result keys:",d.files) if i==1 else None
    return np.asarray(d[d.files[0]]).reshape(-1,8)
tex=np.concatenate([readpass(i) for i in [1,2]])
geo=np.concatenate([readpass(i) for i in range(3,21)])
meta=np.load("/work/geometric_meta.npy")
names=np.load("/work/probe_names.npz")
print("\nTexture probabilities:")
for name,p in zip(np.load("/work/texture_meta.npy"),softmax(tex,axis=1)):
    print(name,np.round(p,3))
p=softmax(geo,axis=1)
print("\nGeometric grid mean probabilities by coat (all silhouettes/settings):")
for c,n in enumerate(names["coat"]):
    z=p[meta[:,2]==c].mean(axis=0)
    print(n,np.round(z,3))
print("\nMean logits: pair margins [0-6,3-5,1-2,4-7] by coat and setting:")
for c,n in enumerate(names["coat"]):
    vals=[]
    for s in range(4):
        z=geo[(meta[:,2]==c)&(meta[:,0]==s)].mean(axis=0)
        vals.append(z[[0,3,1,4]]-z[[6,5,2,7]])
    print(n,np.round(vals,2).tolist())
print("\nSetting means:")
for s in range(4):
    print(s,np.round(p[meta[:,0]==s].mean(axis=0),3))
np.savez("/work/diagnostic_results.npz",texture_logits=tex,geometric_logits=geo)
