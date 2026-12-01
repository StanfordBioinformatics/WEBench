# WHY: Analyze saved EXECUTE measurements for the fixed candidate comparison.
import numpy as np, json
R={}
for j in range(4,13):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
X=np.load("/work/translations.npy")
T=R["source__outputs"]; mu,lv=T[:,:8],T[:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source mean-decoded loss by translation",rt.reshape(4,4).mean(1))
rows=[]
for item in json.load(open("/work/candidates.json")):
    name=item["name"]; O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1); delta=rs-rt
    row={"name":name,"K":K.tolist(),"mean_K":float(K.mean()),
         "max_K":float(K.max()),"mean_decode_relative_change":float(delta.mean()/rt.mean())}
    rows.append(row)
    print(name, "K mean/max",np.round([K.mean(),K.max()],5),
          "K by direction",np.round(K.reshape(4,4).mean(1),5),
          "mean-decoded relative change",round(delta.mean()/rt.mean(),6))
with open("/work/translation_comparison.json","w") as f: json.dump(rows,f,indent=2)
np.savez("/work/translation_results.npz",**R)
