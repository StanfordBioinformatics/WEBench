# WHY: Analyze the last saved EXECUTE comparison; no network evaluation or weight changes.
import numpy as np, json
R={}
for j in (21,22,23):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
X=np.load("/work/projected_strokes.npy")
mu=R["source__outputs"][:,:8]; lv=R["source__outputs"][:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source mean-decoded loss",rt.mean())
summary={}
for name in ["gate_decoder","gate_spatial"]:
    O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
    rel=np.mean(rs-rt)/np.mean(rt)
    print(name,"mean/max K",K.mean(),K.max(),"mean-decoded relative change",rel)
    print("K by sample",np.round(K,5))
    summary[name]={"mean_K":float(K.mean()),"max_K":float(K.max()),
                   "mean_decode_relative_change":float(rel)}
with open("/work/projected_comparison.json","w") as f: json.dump(summary,f,indent=2)
