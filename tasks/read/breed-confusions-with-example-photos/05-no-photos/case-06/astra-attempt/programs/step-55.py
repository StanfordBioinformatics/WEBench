# WHY: Summarize recorded diagnostics and verify weight preservation; no network evaluation or fitting.
import numpy as np
from scipy.special import softmax
def outputs(start,end):
    return np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"].reshape(-1,8)
                           for i in range(start,end+1)])
t=outputs(21,28); f=outputs(29,36); c=outputs(37,48)
tm=np.load("/work/scale_texture_meta.npy")
fm=np.load("/work/facecard_meta.npy")
cm=np.load("/work/crop_meta.npy")
tn=["ruddy","silver","dark-gray-brown","gold"]
sn=["grain","elongated-fur","spots","rosettes"]
print("Scale-controlled textures: mean softmax by palette/style")
for pi,pname in enumerate(tn):
    for si,sname in enumerate(sn):
        z=softmax(t[(tm[:,0]==pi)&(tm[:,1]==si)],axis=1).mean(axis=0)
        print(pname,sname,np.round(z,3))
print("\nFace cards: mean softmax by palette")
for pi,name in enumerate(["white","fawn","black","blue-gray"]):
    z=softmax(f[fm[:,0]==pi],axis=1).mean(axis=0)
    print(name,np.round(z,3),
          "mean margin 1-2 / 4-7",
          np.round((f[fm[:,0]==pi][:,[1,4]]-f[fm[:,0]==pi][:,[2,7]]).mean(axis=0),3))
print("\nCrops: mean softmax by coat, pooling the fixed nuisance grid")
names=np.load("/work/probe_names.npz")["coat"]
for ci,name in enumerate(names):
    z=softmax(c[cm[:,2]==ci],axis=1).mean(axis=0)
    print(name,np.round(z,3))
old=np.load("/work/weight_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),old[k]) for k in old.files)
print("\nAll supplied arrays unchanged:",unchanged)
assert unchanged
np.savez("/work/final_diagnostic_results.npz",texture_logits=t,facecard_logits=f,crop_logits=c)
