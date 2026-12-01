# WHY: Compare already-built candidates using saved EXECUTE outputs; no network is run and no weights are fitted or changed.
import numpy as np, json
X=np.load("/work/cal_00_16.npy")
manifest=json.load(open("/work/candidates.json"))
src=np.load("/work/pass_1.npz")
T=src["source__outputs"]
Gt=src["source__decoded"]
Rt=np.sum((X-Gt)**2,axis=1)
print("Source logvar: per-coordinate mean",np.round(T[:,8:].mean(axis=0),4))
print("Source logvar range:",T[:,8:].min(),T[:,8:].max())
print("Source mean-decoded squared error:",Rt.mean())
print("name              meanK      upper(meanK) p95K       maxK       mean-decoded_delta  upper_delta  decode_diff2  latentW2")
rows=[]
records=[{"pass":1,"name":"source","start":0,"stop":16}]
for p,item in enumerate(manifest,2):
    name=item["name"]
    f=np.load(f"/work/pass_{p}.npz")
    S=f[name+"__outputs"]; Gs=f[name+"__decoded"]
    dm=S[:,:8]-T[:,:8]
    dl=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(dl)-dl+dm**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-Gs)**2,axis=1)-Rt
    W2=np.sum(dm**2+(np.exp(T[:,8:]/2)-np.exp(S[:,8:]/2))**2,axis=1)
    row=dict(name=name,meanK=float(K.mean()),upperK=float(K.mean()+1.96*K.std(ddof=1)/4),
             p95K=float(np.quantile(K,.95)),maxK=float(K.max()),
             mean_decoded_delta=float(dr.mean()/Rt.mean()),
             upper_decoded_delta=float((dr.mean()+1.96*dr.std(ddof=1)/4)/Rt.mean()),
             decode_diff2=float(np.mean(np.sum((Gs-Gt)**2,axis=1))),latentW2=float(W2.mean()))
    rows.append(row)
    records.append({"pass":p,"name":name,"start":0,"stop":16})
for d in sorted(rows,key=lambda r:r["meanK"]):
    print(f'{d["name"]:18s} {d["meanK"]:10.6f} {d["upperK"]:12.6f} {d["p95K"]:10.6f} {d["maxK"]:10.6f} '
          f'{d["mean_decoded_delta"]:17.6f} {d["upper_decoded_delta"]:12.6f} {d["decode_diff2"]:12.6f} {d["latentW2"]:10.6f}')
json.dump(rows,open("/work/screen_metrics.json","w"),indent=2)
json.dump(records,open("/work/execute_records.json","w"),indent=2)
