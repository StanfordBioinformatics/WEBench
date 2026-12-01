# WHY: Analyze saved evaluations and prepare fixed input-only robustness perturbations.
import numpy as np, json
from scipy.ndimage import map_coordinates
A=np.load("/work/source_arrays.npz"); X=A["X_cal"]
T=np.load("/work/pass_1.npz")
t=T["source__outputs"]; yt=T["source__decoded"]
mu,l=t[:,:8],t[:,8:]; rt=np.sum((X-yt)**2,axis=1)
records=[]
for p in range(2,24):
    F=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in F.files if k.endswith("__outputs"))
    name=key[:-9]; s=F[key]; ys=F[name+"__decoded"]
    ms,ls=s[:,:8],s[:,8:]
    kval=np.sum(np.exp(l-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-l,axis=1)/16
    dr=np.sum((X-ys)**2,axis=1)-rt
    records.append(dict(name=name,pass_id=p,meanK=float(kval.mean()),maxK=float(kval.max()),
                        q95K=float(np.quantile(kval,.95)),
                        det_ratio=float(dr.mean()/rt.mean()),
                        det_ratio_se=float(dr.std(ddof=1)/4/rt.mean()),
                        logvar_rms=float(np.sqrt(np.mean((ls-l)**2)))))
print("name                meanK     maxK      q95K    deterministic_recon_ratio")
for r in sorted(records,key=lambda r:r["meanK"]):
    print(f'{r["name"]:20s} {r["meanK"]:.6f}  {r["maxK"]:.6f}  {r["q95K"]:.6f}  {r["det_ratio"]:+.6f}')
with open("/work/calibration_comparison.json","w") as f:json.dump(records,f,indent=2)

rng=np.random.default_rng(823019)
m=X.mean(0); C=(X-m).T@(X-m)/len(X)
v=.5*np.diag(C)+.325*m*(1-m)+.0002
jitter=np.clip(X+.6*rng.normal(size=X.shape)*np.sqrt(v),0,1)
jitter[:,::8]=X[:,::8]  # retain the observed left boundary
jitter=np.round(16*jitter)/16
np.save("/work/robust_pixel.npy",jitter)
yy,xx=np.mgrid[0:8,0:8]
warps=[]
for i,img in enumerate(X.reshape(-1,8,8)):
    dx=(.40 if i%2==0 else -.40)+.16*np.sin((yy+i)*np.pi/7)
    dy=(.30 if (i//2)%2==0 else -.30)+.12*np.sin((xx+2*i)*np.pi/7)
    z=map_coordinates(img,[yy-dy,xx-dx],order=1,mode="constant",cval=0.)
    z[:,0]=img[:,0]
    z[:,7]=img[:,7]
    warps.append(np.round(16*np.clip(z,0,1))/16)
warps=np.asarray(warps).reshape(16,64)
np.save("/work/robust_warp.npy",warps)
print("Input perturbation RMS:",np.sqrt(np.mean((jitter-X)**2)),
      np.sqrt(np.mean((warps-X)**2)))
