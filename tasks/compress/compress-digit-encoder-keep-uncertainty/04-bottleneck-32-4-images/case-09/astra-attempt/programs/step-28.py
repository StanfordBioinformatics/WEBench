# WHY: Compare fixed candidates using saved EXECUTE results, without optimizing weights.
import numpy as np, json
names=["gate_decoder","conservative_decoder","gate_spatial"]
summaries={}
for label,start,filename in [("half_shifts",13,"half_shifts.npy"),("strokes",17,"stroke_digits.npy")]:
    R={}
    for j in range(start,start+4):
        with np.load(f"/work/pass_{j}.npz") as f:
            R.update({k:f[k] for k in f.files})
    X=np.load("/work/"+filename)
    O=R["source__outputs"]; mu,lv=O[:,:8],O[:,8:]
    rt=np.sum((R["source__decoded"]-X)**2,axis=1)
    print("\n",label,"source mean-decoded loss",rt.mean())
    summaries[label]={}
    for name in names:
        O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
        K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
        rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
        delta=rs-rt
        dc=R[name+"__decoded"]-R["source__decoded"]
        print(name,"K mean/max",np.round([K.mean(),K.max()],6),
              "mean-decoded relative change",round(delta.mean()/rt.mean(),6),
              "decoded difference MSE",round(np.mean(np.sum(dc*dc,axis=1)),6))
        print(" K by sample",np.round(K,5))
        summaries[label][name]={"K":K.tolist(),"mean_K":float(K.mean()),"max_K":float(K.max()),
                               "mean_decode_relative_change":float(delta.mean()/rt.mean())}
    np.savez("/work/"+label+"_results.npz",**R)
with open("/work/diagnostics.json","w") as f: json.dump(summaries,f,indent=2)
