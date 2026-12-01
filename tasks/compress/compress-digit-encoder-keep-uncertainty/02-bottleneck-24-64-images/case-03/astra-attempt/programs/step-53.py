# WHY: Analyze saved EXECUTE outputs and compare the already-built candidates; no networks run here.
import numpy as np, json
from pathlib import Path
X = np.load("/work/eval_inputs.npy")
def read_group(name, first):
    oo, dd = [], []
    for j in range(5):
        f = np.load(f"/work/pass_{first+j}.npz")
        oo.append(f[name+"__outputs"])
        dd.append(f[name+"__decoded"])
    return np.vstack(oo), np.vstack(dd)

src, dec = read_group("source", 1)
mu, lv = src[:,:8], src[:,8:]
base = np.sum((X-dec)**2,axis=1)
print("Source calibration logvar mean/min/max:", lv[:64].mean(),lv[:64].min(),lv[:64].max())
print("Source calibration decoded-mean reconstruction loss:", base[:64].mean())
records = []
cache = {"source_outputs":src, "source_decoded":dec}
for i in range(9):
    name = f"c{i:02d}"
    out, dd = read_group(name, 6+5*i)
    dm = out[:,:8]-mu
    dl = out[:,8:]-lv
    kval = np.sum(np.expm1(-dl)+dm**2*np.exp(-out[:,8:])+dl,axis=1)/16
    diff = np.sum((X-dd)**2,axis=1)-base
    w2 = np.sum(dm**2+(np.exp(out[:,8:]/2)-np.exp(lv/2))**2,axis=1)
    cache[name+"_outputs"] = out
    cache[name+"_decoded"] = dd
    cache[name+"_K"] = kval
    for label, sel in [("calibration",slice(0,64)),("translated",slice(64,80))]:
        k, r, bt = kval[sel], diff[sel], base[sel]
        n = len(k)
        rec = dict(candidate=name, set=label,
                   K_mean=float(k.mean()),
                   K_mean_upper95=float(k.mean()+1.96*k.std(ddof=1)/np.sqrt(n)),
                   K_p95=float(np.quantile(k,.95)),
                   K_max=float(k.max()),
                   decoded_mean_deterioration=float(r.mean()/bt.mean()),
                   decoded_mean_deterioration_upper95=float((r.mean()+1.96*r.std(ddof=1)/np.sqrt(n))/bt.mean()),
                   latent_W2_mean=float(w2[sel].mean()),
                   mu_RMSE=float(np.sqrt(np.mean(dm[sel]**2))),
                   logvar_RMSE=float(np.sqrt(np.mean(dl[sel]**2))))
        records.append(rec)
        print(json.dumps(rec))
np.savez("/work/comparison_arrays.npz", **cache)
Path("/work/comparison_metrics.json").write_text(json.dumps(records,indent=2))
