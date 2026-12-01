# WHY: Analyze saved EXECUTE results to compare the three existing head-aware candidates.
import numpy as np
import json
P = np.load("/work/probe_metadata.npz")
X, kinds = P["inputs"], P["kinds"]
names = ["source", "emp_head", "reg_head", "spatial_head"]
data = {}
for j, name in enumerate(names):
    files = [np.load(f"/work/pass_{29+5*j+i}.npz") for i in range(5)]
    data[name] = {
        key: np.concatenate([f[f"{name}__{key}"] for f in files])
        for key in ["outputs", "decoded"]
    }
T = data["source"]["outputs"]
mu, lv = T[:, :8], T[:, 8:]
rt = np.sum((X-data["source"]["decoded"])**2, axis=1)
results = {}
for name in names[1:]:
    S = data[name]["outputs"]
    dm, dl = S[:, :8]-mu, S[:, 8:]-lv
    K = np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-S[:, 8:]), axis=1)/16
    rs = np.sum((X-data[name]["decoded"])**2, axis=1)
    dd = np.sum((data[name]["decoded"]-data["source"]["decoded"])**2, axis=1)
    w2 = np.sum(dm**2+(np.exp(S[:,8:]/2)-np.exp(lv/2))**2, axis=1)
    results[name] = {}
    for kind in ["all", *sorted(set(kinds))]:
        mask = np.ones(len(X), dtype=bool) if kind == "all" else kinds == kind
        k, dr, r = K[mask], (rs-rt)[mask], rt[mask]
        rec = dict(
            n=int(mask.sum()), KL_mean=float(k.mean()),
            KL_p95=float(np.quantile(k,.95)), KL_max=float(k.max()),
            decoded_mean_deterioration=float(dr.mean()/r.mean()),
            decoded_displacement_SSE=float(dd[mask].mean()),
            latent_W2_mean=float(w2[mask].mean()))
        results[name][kind] = rec
        print(name, kind, json.dumps(rec, sort_keys=True))
np.savez("/work/probe_comparison.npz",
         **{f"{name}_{key}": arr for name, dd in data.items() for key, arr in dd.items()})
with open("/work/probe_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print("Probe images are dependent perturbations, not independent hidden-test samples.")
