# WHY: Compare already-built candidates using saved EXECUTE outputs; do not run networks or fit weights.
import numpy as np, json
z=np.load("/work/source_arrays.npz")
X=z["X_cal"]
source=[]
decoded=[]
for p in range(1,5):
    q=np.load(f"/work/pass_{p}.npz")
    source.append(q["source__outputs"])
    decoded.append(q["source__decoded"])
T=np.concatenate(source)
Y=np.concatenate(decoded)
np.savez("/work/source_measurements.npz",outputs=T,decoded=Y)
print("Source logvar means:",T[:,8:].mean(axis=0))
print("Source logvar min/max:",T[:,8:].min(),T[:,8:].max())
print("Source mean-decoded SSE:",np.sum((X-Y)**2,axis=1).mean())
bank=json.load(open("/work/candidate_bank.json"))
report=[]
for p,item in enumerate(bank,start=5):
    name=item["name"]
    q=np.load(f"/work/pass_{p}.npz")
    S=q[f"{name}__outputs"]
    y=q[f"{name}__decoded"]
    t=T[:16]
    v=t[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-t[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    R0=np.sum((X[:16]-Y[:16])**2,axis=1)
    dr=np.sum((X[:16]-y)**2,axis=1)-R0
    stats={"name":name,"meanK":float(K.mean()),"maxK":float(K.max()),
           "q95K":float(np.quantile(K,.95)),"det_recon_rel":float(dr.mean()/R0.mean()),
           "det_upper_rel":float((dr.mean()+1.96*dr.std(ddof=1)/4)/R0.mean()),
           "decoded_delta_mse":float(np.mean(np.sum((y-Y[:16])**2,axis=1)))}
    report.append(stats)
    print(stats)
np.savez("/work/first_comparison.npz",**{r["name"]:np.array([r["meanK"],r["maxK"],r["det_recon_rel"]]) for r in report})
