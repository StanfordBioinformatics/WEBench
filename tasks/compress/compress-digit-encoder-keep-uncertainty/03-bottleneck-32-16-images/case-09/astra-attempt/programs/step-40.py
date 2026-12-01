# WHY: Compute comparison metrics solely from previously returned EXECUTE outputs.
import numpy as np, json
from pathlib import Path
rows=[]
for i in range(21,35):
    kind="hshift" if i%2==1 else "vshift"
    refpass=19 if kind=="hshift" else 20
    x=np.load(f"/work/eval_{kind}.npy")
    ref=np.load(f"/work/pass_{refpass}.npz")
    t,td=ref["source__outputs"],ref["source__decoded"]
    rt=np.sum((td-x)**2,axis=1)
    p=np.load(f"/work/pass_{i}.npz")
    key=next(k for k in p.files if k.endswith("__outputs"))
    name=key[:-9]; o=p[key]; dec=p[name+"__decoded"]
    dl=t[:,8:]-o[:,8:]
    k=np.sum(np.expm1(dl)-dl+(o[:,:8]-t[:,:8])**2*np.exp(-o[:,8:]),axis=1)/16
    rd=np.sum((dec-x)**2,axis=1)-rt
    row=dict(name=name,kind=kind,pass_id=i,mean_K=float(k.mean()),max_K=float(k.max()),
             det_recon_ratio=float(rd.mean()/rt.mean()),
             det_recon_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()),
             mean_rmse=float(np.sqrt(np.mean((o[:,:8]-t[:,:8])**2))),
             logvar_rmse=float(np.sqrt(np.mean((o[:,8:]-t[:,8:])**2))))
    rows.append(row)
    print("%-25s %-6s K %.6f max %.6f detR %+.5f detR_upper %+.5f" %
          (name,kind,row["mean_K"],row["max_K"],row["det_recon_ratio"],row["det_recon_upper"]))
Path("/work/shift_results.json").write_text(json.dumps(rows,indent=2))
print("Mean shift KL by candidate:")
for name in sorted(set(r["name"] for r in rows),
                   key=lambda n:np.mean([r["mean_K"] for r in rows if r["name"]==n])):
    rr=[r for r in rows if r["name"]==name]
    print(name,np.mean([r["mean_K"] for r in rr]),max(r["max_K"] for r in rr))
