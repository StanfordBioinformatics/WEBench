# WHY: Compare saved EXECUTE outputs for the fixed candidates on diagnostic
# perturbations; no network evaluation or weight fitting is performed.
import numpy as np
import json
from pathlib import Path
mapping = {
    "source": [32,33,34],
    "c04_cross15": [35,36,37],
    "c05_cross3_15": [38,39,40],
    "c07_cross35": [41,42,43],
    "c09_crossraw": [44,45,46],
    "c10_cross05": [47,48,49],
}
all_metrics = {}
for batch, label in enumerate(["horizontal shift","vertical shift","pixel noise"]):
    X = np.load(f"/work/stress{batch}.npy")
    z = np.load(f"/work/pass_{mapping['source'][batch]}.npz")
    T, TD = z["source__outputs"], z["source__decoded"]
    rt = np.sum((X-TD)**2, axis=1)
    print("\n",label, "; source decoded-mean loss",rt.mean())
    print("name                    meanK    p95K     maxK    dec_diff%")
    for name in list(mapping)[1:]:
        z = np.load(f"/work/pass_{mapping[name][batch]}.npz")
        S, SD = z[name+"__outputs"], z[name+"__decoded"]
        dl = S[:,8:]-T[:,8:]
        k = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        dr = np.sum((X-SD)**2,axis=1)-rt
        print(f"{name:22s} {k.mean():.6f} {np.quantile(k,.95):.6f}"
              f" {k.max():.6f} {100*dr.mean()/rt.mean():9.4f}")
        all_metrics.setdefault(name,[]).append((k,dr,rt))
print("\nAll 48 diagnostics; upper means use 1.96 standard errors, descriptive only.")
for name, entries in all_metrics.items():
    k,dr,rt = [np.concatenate([e[j] for e in entries]) for j in range(3)]
    print(name, "meanK",k.mean(),
          "upper_meanK",k.mean()+1.96*k.std(ddof=1)/np.sqrt(len(k)),
          "p95K",np.quantile(k,.95),
          "decoded_diff_percent",100*dr.mean()/rt.mean(),
          "upper_decoded_diff_percent",
          100*(dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(len(dr)))/rt.mean())
Path("/work/stress_pass_map.json").write_text(json.dumps(mapping))
