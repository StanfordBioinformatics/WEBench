# WHY: Analyze saved EXECUTE results and create evaluation-only stress inputs; no weights are changed.
import numpy as np, json
from pathlib import Path
from scipy.ndimage import gaussian_filter, map_coordinates
rows=[]
for i in range(37,45):
    kind="rotate" if i%2==1 else "shear"
    refpass=35 if kind=="rotate" else 36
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
             det_recon_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
    rows.append(row)
    print("%-25s %-6s K %.6f max %.6f detR %+.5f detR_upper %+.5f" %
          (name,kind,row["mean_K"],row["max_K"],row["det_recon_ratio"],row["det_recon_upper"]))
Path("/work/warp_results.json").write_text(json.dumps(rows,indent=2))
allrows=json.loads(Path("/work/cal_results.json").read_text())+json.loads(Path("/work/shift_results.json").read_text())+rows
print("Combined comparison (descriptive, not hidden-test confidence intervals):")
for name in sorted(set(r["name"] for r in rows)):
    rr=[r for r in allrows if r["name"]==name]
    print(name,"mean K",np.mean([r["mean_K"] for r in rr]),"max K",max(r["max_K"] for r in rr))
x=np.load("/work/cal.npy").reshape(16,8,8)
rng=np.random.default_rng(202608)
rr,cc=np.meshgrid(np.arange(8.),np.arange(8.),indexing="ij")
elastic=[]; noisy=[]
for img in x:
    fields=[]
    for j in range(2):
        f=gaussian_filter(rng.normal(size=(8,8)),.8,mode="reflect")
        f=.20*f/np.sqrt(np.mean(f*f))
        fields.append(f)
    y=map_coordinates(img,[rr+fields[0],cc+fields[1]],order=1,mode="grid-constant",cval=0.)
    elastic.append(np.round(np.clip(y,0,1)*16)/16)
    # Pixel perturbations only in the non-border portion of the image.
    noise=rng.normal(0,.065,size=(8,8))
    noise[:,[0,7]]=0.
    y=np.clip(img+noise,0,1)
    noisy.append(np.round(y*16)/16)
np.save("/work/eval_elastic.npy",np.asarray(elastic).reshape(16,64))
np.save("/work/eval_pixel.npy",np.asarray(noisy).reshape(16,64))
print("Saved elastic and pixel-perturbation evaluation sets.")
