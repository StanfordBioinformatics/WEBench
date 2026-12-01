# WHY: Compare already-built candidates using outputs returned by EXECUTE; no network evaluation occurs here.
import numpy as np, json
from pathlib import Path
p=np.load("/work/pass_1.npz")
print("Source result keys:",p.files)
t=p["source__outputs"]; td=p["source__decoded"]
x=np.load("/work/cal.npy")
print("Source logvar mean/range:",t[:,8:].mean(axis=0),t[:,8:].min(),t[:,8:].max())
rt=np.sum((td-x)**2,axis=1)
print("Source deterministic reconstruction MSE sum:",rt.mean())
rows=[]
for i in [2,3,4]:
    q=np.load(f"/work/pass_{i}.npz")
    key=next(k for k in q.files if k.endswith("__outputs"))
    name=key[:-9]
    o=q[key]; dec=q[name+"__decoded"]
    dl=t[:,8:]-o[:,8:]
    k=np.sum(np.expm1(dl)-dl+(o[:,:8]-t[:,:8])**2*np.exp(-o[:,8:]),axis=1)/16
    diff=np.sum((dec-x)**2,axis=1)-rt
    row=dict(name=name,pass_id=i,mean_K=float(k.mean()),max_K=float(k.max()),
             upper_K=float(k.mean()+1.96*k.std(ddof=1)/4),
             det_recon_ratio=float(diff.mean()/rt.mean()),
             output_mean_rmse=float(np.sqrt(np.mean((o[:,:8]-t[:,:8])**2))))
    rows.append(row)
    print(row)
np.savez("/work/cal_reference.npz",outputs=t,decoded=td,recon=rt)
Path("/work/cal_results.json").write_text(json.dumps(rows,indent=2))
