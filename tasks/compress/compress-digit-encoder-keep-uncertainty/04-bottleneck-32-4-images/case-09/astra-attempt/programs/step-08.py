# WHY: Compare already-built candidates using only saved EXECUTE outputs.
import numpy as np, json
R={}
for j in (1,2,3):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
print("Result keys:",list(R))
T=R["source__outputs"]; X=np.load("/work/cal.npy")
mu,lv=T[:,:8],T[:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source logvar range",lv.min(),lv.max())
print("Source mean-decoded squared errors",rt)
rows=[]
for item in json.load(open("/work/candidates.json")):
    name=item["name"]
    O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
    delta=rs-rt
    row={"name":name,"K":K.tolist(),"mean_K":float(K.mean()),
         "mean_decode_relative_change":float(delta.mean()/rt.mean()),
         "mean_abs_mu_difference":float(np.mean(np.abs(ms-mu)))}
    rows.append(row)
    print(name,"K",np.round(K,6),"mean",round(K.mean(),6),
          "mean-decoded relative change",round(delta.mean()/rt.mean(),6))
with open("/work/cal_comparison.json","w") as f: json.dump(rows,f,indent=2)
np.savez("/work/cal_results.npz",**R)
