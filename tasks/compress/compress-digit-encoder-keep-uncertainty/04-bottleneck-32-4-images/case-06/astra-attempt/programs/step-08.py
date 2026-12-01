# WHY: Compare already-built candidates using saved EXECUTE outputs; no forward
# computations or fitting are performed.
import numpy as np, json
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
D = src["source__decoded"]
X = np.load("/work/calibration.npy")
base = np.sum((X-D)**2,axis=1)
print("Source deterministic reconstruction errors:", base)
print("Source logvar range:", T[:,8:].min(), T[:,8:].max())
records = []
for pn in range(1,5):
    f = np.load(f"/work/pass_{pn}.npz")
    for key in f.files:
        if not key.endswith("__outputs") or key.startswith("source__"):
            continue
        name = key[:-len("__outputs")]
        P = f[key]
        dm = P[:,:8]-T[:,:8]
        dl = P[:,8:]-T[:,8:]
        kl = np.sum(np.expm1(-dl) + dl + dm*dm*np.exp(-P[:,8:]),axis=1)/16
        dc = f[name+"__decoded"]
        drecon = np.sum((X-dc)**2,axis=1)-base
        rec = dict(name=name,mean_kl=float(kl.mean()),max_kl=float(kl.max()),
                   mean_mu_rmse=float(np.sqrt(np.mean(dm*dm))),
                   deterministic_recon_ratio=float(drecon.mean()/base.mean()))
        records.append(rec)
        print(name, "K=",np.round(kl,6),"mu RMSE",round(rec["mean_mu_rmse"],6),
              "det. reconstruction change",round(rec["deterministic_recon_ratio"],6))
with open("/work/calibration_comparison.json","w") as f:
    json.dump(records,f,indent=2)
