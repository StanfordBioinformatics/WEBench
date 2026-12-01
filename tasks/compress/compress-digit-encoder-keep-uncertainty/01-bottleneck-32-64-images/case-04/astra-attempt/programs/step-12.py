# WHY: Analyze already-produced EXECUTE outputs; no networks are run or fitted.
import numpy as np, json
X=np.load("/work/cal_0.npy")
T=np.load("/work/pass_1.npz")
t=T["source__outputs"]; gt=T["source__decoded"]
rt=np.sum((X-gt)**2,axis=1)
print("Source mean logvar by coordinate:",t[:,8:].mean(axis=0))
print("Source mean-latent reconstruction MSE sum:",rt.mean())
rows=[]
for i,c in enumerate(json.load(open("/work/candidates.json")),2):
    p=np.load(f"/work/pass_{i}.npz")
    y=p[c["name"]+"__outputs"]; gs=p[c["name"]+"__decoded"]
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    r={"name":c["name"],"Kmean":float(k.mean()),"Kmax":float(k.max()),
       "Kp95":float(np.quantile(k,.95)),
       "mean_decode_deterioration":float(dr.mean()/rt.mean()),
       "mean_decode_change_norm":float(np.sqrt(np.mean(np.sum((gs-gt)**2,axis=1))))}
    rows.append(r)
    print(r)
json.dump(rows,open("/work/batch0_comparison.json","w"),indent=2)
