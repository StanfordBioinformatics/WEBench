# WHY: Analyze cached outputs, then prepare image-only perturbations for EXECUTE.
# Candidate weights remain unchanged; no network is evaluated here.
import numpy as np, json
from pathlib import Path
from scipy.ndimage import shift
src=np.load("/work/source_measurements.npz")
X=np.load("/work/source_arrays.npz")["X_cal"][np.load("/work/calibration_order.npy")]
ids=[21,22,15,17]
last={21:[27,28],22:[29,30],15:[31,32],17:[33,34]}
rows=[]
for i in ids:
    old=np.load(f"/work/measured_{i:02d}_32.npz")
    arrays={}
    for k in ["outputs","decoded"]:
        arrays[k]=np.concatenate([old[k]]+[np.load(f"/work/pass_{p}.npz")[f"candidate_{i:02d}__{k}"] for p in last[i]])
    np.savez(f"/work/measured_{i:02d}_64.npz",**arrays)
    out=arrays["outputs"]; dec=arrays["decoded"]
    mt=src["outputs"][:,:8]; lt=src["outputs"][:,8:]
    ms=out[:,:8]; ls=out[:,8:]
    kl=(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt).sum(axis=1)/16
    rt=((X-src["decoded"])**2).sum(axis=1)
    delta=((X-dec)**2).sum(axis=1)-rt
    row=dict(id=i,Kmean=float(kl.mean()),Kmean_upper64=float(kl.mean()+1.96*kl.std(ddof=1)/8),
        K95=float(np.quantile(kl,.95)),K97=float(np.quantile(kl,.97)),Kmax=float(kl.max()),
        recon_at_mean_change=float(delta.mean()/rt.mean()),
        recon_at_mean_upper64=float((delta.mean()+1.96*delta.std(ddof=1)/8)/rt.mean()),
        mu_RMSE=float(np.sqrt(np.mean((ms-mt)**2))),
        logvar_RMSE=float(np.sqrt(np.mean((ls-lt)**2))),
        logvar_bias=float(np.mean(ls-lt)))
    rows.append(row)
for row in sorted(rows,key=lambda x:x["Kmean"]):
    print(row)
Path("/work/comparison64.json").write_text(json.dumps(rows,indent=2))

# Predetermined perturbations: small translations and one-quantum pixel changes.
# These are generated images only, never network-derived training targets.
rng=np.random.default_rng(202607)
aug=[]
for j,x in enumerate(X):
    im=x.reshape(8,8)
    offsets=rng.uniform(-.25,.25,size=2)
    moved=shift(im,offsets,order=1,mode="constant",cval=0.0,prefilter=False)
    perturb=rng.choice([-1.,0.,1.],size=(8,8),p=[.2,.6,.2])/16
    # Keep the black background black.
    perturbed=moved+perturb*(moved>0.01)
    aug.append(np.round(np.clip(perturbed,0,1)*16).ravel()/16)
aug=np.asarray(aug)
np.save("/work/stress_inputs.npy",aug)
for s in range(0,64,16):
    np.save(f"/work/stress_{s:02d}_{s+16:02d}.npy",aug[s:s+16])
print("Stress perturbation RMS:",np.sqrt(np.mean((aug-X)**2)))
