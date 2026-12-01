# WHY: Analyze EXECUTE results and prepare evaluation-only image transformations, without running networks.
import numpy as np, json
from pathlib import Path
from scipy.ndimage import map_coordinates
x=np.load("/work/cal.npy")
ref=np.load("/work/cal_reference.npz")
t,rt=ref["outputs"],ref["recon"]
rows=[]
for i in range(2,19):
    p=np.load(f"/work/pass_{i}.npz")
    key=next(k for k in p.files if k.endswith("__outputs"))
    name=key[:-9]; o=p[key]; dec=p[name+"__decoded"]
    dl=t[:,8:]-o[:,8:]
    k=np.sum(np.expm1(dl)-dl+(o[:,:8]-t[:,:8])**2*np.exp(-o[:,8:]),axis=1)/16
    rd=np.sum((dec-x)**2,axis=1)-rt
    row=dict(name=name,pass_id=i,mean_K=float(k.mean()),max_K=float(k.max()),
             upper_K=float(k.mean()+1.96*k.std(ddof=1)/4),
             det_recon_ratio=float(rd.mean()/rt.mean()),
             mean_rmse=float(np.sqrt(np.mean((o[:,:8]-t[:,:8])**2))),
             logvar_rmse=float(np.sqrt(np.mean((o[:,8:]-t[:,8:])**2))))
    rows.append(row)
for row in sorted(rows,key=lambda r:r["mean_K"]):
    print("%-25s K %.6f max %.6f detR %+.5f muRMSE %.5f lRMSE %.5f" %
          (row["name"],row["mean_K"],row["max_K"],row["det_recon_ratio"],row["mean_rmse"],row["logvar_rmse"]))
Path("/work/cal_results.json").write_text(json.dumps(rows,indent=2))
# These fixed transformations are only inputs for future EXECUTE calls.
rr,cc=np.meshgrid(np.arange(8.),np.arange(8.),indexing="ij")
sets={}
for kind in ["hshift","vshift","rotate","shear"]:
    out=[]
    for i,img in enumerate(x.reshape(-1,8,8)):
        sign=1 if i%2==0 else -1
        if kind=="hshift":
            r,c=rr,cc-sign*.35
        elif kind=="vshift":
            r,c=rr-sign*.35,cc
        elif kind=="rotate":
            theta=sign*np.deg2rad(9)
            r=np.cos(theta)*(rr-3.5)+np.sin(theta)*(cc-3.5)+3.5
            c=-np.sin(theta)*(rr-3.5)+np.cos(theta)*(cc-3.5)+3.5
        else:
            r=rr
            c=cc-sign*.16*(rr-3.5)
        y=map_coordinates(img,[r,c],order=1,mode="grid-constant",cval=0.)
        out.append(np.round(np.clip(y,0,1)*16)/16)
    arr=np.asarray(out).reshape(16,64)
    file=f"/work/eval_{kind}.npy"
    np.save(file,arr)
    sets[kind]=file
Path("/work/eval_sets.json").write_text(json.dumps(sets,indent=2))
print("Saved evaluation inputs:",sets)
