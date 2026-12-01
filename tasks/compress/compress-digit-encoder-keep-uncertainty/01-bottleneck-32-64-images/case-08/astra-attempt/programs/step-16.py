# WHY: Analyze saved EXECUTE outputs only; do not evaluate a network or change weights.
import numpy as np, json
X = np.load("/work/cal.npy")
src = [np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
T = np.concatenate([p["source__outputs"] for p in src])
DT = np.concatenate([p["source__decoded"] for p in src])
np.savez("/work/source_results.npz", outputs=T, decoded=DT)
print("Source logvar per-coordinate means:", T[:,8:].mean(axis=0))
print("Source deterministic reconstruction error:", np.mean(np.sum((X-DT)**2,axis=1)))
specs = json.load(open("/work/candidate_designs.json"))
records = []
for i, spec in enumerate(specs):
    name = spec["name"]
    f = np.load(f"/work/pass_{i+5}.npz")
    S, DS = f[name+"__outputs"], f[name+"__decoded"]
    t = T[:16]
    delta = S[:,8:]-t[:,8:]
    K = np.sum(np.expm1(-delta)+delta+(S[:,:8]-t[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    rt = np.sum((X[:16]-DT[:16])**2,axis=1)
    dr = np.sum((X[:16]-DS)**2,axis=1)-rt
    rec = dict(name=name, n=16, meanKL=float(K.mean()), p95KL=float(np.quantile(K,.95)),
        maxKL=float(K.max()), det_deterioration=float(dr.mean()/rt.mean()),
        det_upper95=float((dr.mean()+1.96*dr.std(ddof=1)/4)/rt.mean()),
        decoded_difference=float(np.mean(np.sum((DS-DT[:16])**2,axis=1))))
    print(rec)
    records.append(rec)
    np.savez(f"/work/{name}_results0.npz",outputs=S,decoded=DS,K=K)
with open("/work/comparison0.json","w") as f:
    json.dump(records,f,indent=2)
