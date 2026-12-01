# WHY: Aggregate saved EXECUTE measurements for fixed-candidate comparison; this only analyzes returned outputs.
import numpy as np, json
X=np.load("/work/source_arrays.npz")["X_cal"]
records=json.load(open("/work/execute_records.json"))
for p,start in zip([20,21,22],[16,32,48]):
    records.append(dict(pass_=p,name="source",start=start,stop=start+16))
order=["coupled_05","mean_exact","coupled_20","logvar_05","strong_05",
       "logvar_20","strong_20","coupled_50","logvar_50"]
first={r["name"]:r["pass"] for r in records if "pass" in r}
def get(p,name,key):
    return np.load(f"/work/pass_{p}.npz")[name+"__"+key]
T=np.concatenate([get(p,"source","outputs") for p in [1,20,21,22]])
Gt=np.concatenate([get(p,"source","decoded") for p in [1,20,21,22]])
Rt=np.sum((X-Gt)**2,axis=1)
print("Source mean-decoded squared error:",Rt.mean())
print("Source mean logvar:",T[:,8:].mean(axis=0))
print("name          meanK   upperK   p95K     maxK     decoded_delta upper_delta latentW2  mean_dlogvar")
rows=[]
saved={"source_outputs":T,"source_decoded":Gt}
for j,name in enumerate(order):
    ps=[first[name],23+3*j,24+3*j,25+3*j]
    S=np.concatenate([get(p,name,"outputs") for p in ps])
    Gs=np.concatenate([get(p,name,"decoded") for p in ps])
    dm=S[:,:8]-T[:,:8]; dl=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(dl)-dl+dm**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-Gs)**2,axis=1)-Rt
    W2=np.sum(dm**2+(np.exp(T[:,8:]/2)-np.exp(S[:,8:]/2))**2,axis=1)
    row=dict(name=name,passes=ps,meanK=float(K.mean()),
             upperK=float(K.mean()+1.96*K.std(ddof=1)/8),
             p95K=float(np.quantile(K,.95)),maxK=float(K.max()),
             mean_decoded_delta=float(dr.mean()/Rt.mean()),
             upper_decoded_delta=float((dr.mean()+1.96*dr.std(ddof=1)/8)/Rt.mean()),
             latentW2=float(W2.mean()),mean_dlogvar=float(-dl.mean()),
             mean_abs_dlogvar=float(np.abs(dl).mean()),
             per_batch_K=K.reshape(4,16).mean(axis=1).tolist())
    rows.append(row)
    saved[name+"_outputs"]=S; saved[name+"_decoded"]=Gs
    saved[name+"_K"]=K; saved[name+"_decoded_delta"]=dr
    for p,start in zip(ps[1:],[16,32,48]):
        records.append({"pass":p,"name":name,"start":start,"stop":start+16})
for d in sorted(rows,key=lambda a:a["meanK"]):
    print(f'{d["name"]:13s} {d["meanK"]:.6f} {d["upperK"]:.6f} {d["p95K"]:.6f} {d["maxK"]:.6f} '
          f'{d["mean_decoded_delta"]:13.6f} {d["upper_decoded_delta"]:11.6f} '
          f'{d["latentW2"]:.6f} {d["mean_dlogvar"]:.6f}')
    print("  batch mean K:",np.round(d["per_batch_K"],6),
          "mean absolute logvar difference:",round(d["mean_abs_dlogvar"],6))
np.savez("/work/full_measurements.npz",**saved)
json.dump(rows,open("/work/full_metrics.json","w"),indent=2)
json.dump(records,open("/work/execute_records.json","w"),indent=2)
