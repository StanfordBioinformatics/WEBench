# WHY: Compare already-built candidates using EXECUTE outputs, without running or fitting a network.
import numpy as np
import json
Z = np.load("/work/source_arrays.npz")
X = Z["X_cal"]
names = ["source", "emp_hidden", "reg_hidden", "emp_head", "reg_head",
         "spatial_head", "exact_heads"]
data = {}
for j, name in enumerate(names):
    arrays = [np.load(f"/work/pass_{4*j+i+1}.npz") for i in range(4)]
    data[name] = {
        key: np.concatenate([a[f"{name}__{key}"] for a in arrays])
        for key in ["outputs", "decoded"]
    }
T = data["source"]["outputs"]
mu, lv = T[:, :8], T[:, 8:]
rt = np.sum((X-data["source"]["decoded"])**2, axis=1)
print("Source logvar quantiles", np.quantile(lv, [0,.1,.5,.9,1]))
print("Source mean decoded reconstruction SSE", rt.mean())
results = {}
for name in names[1:]:
    P = data[name]["outputs"]
    mup, lvp = P[:, :8], P[:, 8:]
    delta = lvp-lv
    K = np.sum(np.expm1(-delta) + delta + (mup-mu)**2*np.exp(-lvp), axis=1)/16
    rs = np.sum((X-data[name]["decoded"])**2, axis=1)
    dr = rs-rt
    w2 = np.sum((mup-mu)**2 + (np.exp(lvp/2)-np.exp(lv/2))**2, axis=1)
    record = dict(
        KL_mean=float(K.mean()),
        KL_mean_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
        KL_p95=float(np.quantile(K,.95)),
        KL_max=float(K.max()),
        decoded_mean_deterioration=float(dr.mean()/rt.mean()),
        decoded_mean_deterioration_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
        decoded_displacement_SSE=float(np.mean(np.sum(
            (data[name]["decoded"]-data["source"]["decoded"])**2, axis=1))),
        latent_W2_mean=float(w2.mean()),
        logvar_bias=float(delta.mean())
    )
    results[name] = record
    print(name, json.dumps(record, sort_keys=True))
np.savez("/work/calibration_comparison.npz",
         **{f"{name}_{key}": arr for name, dd in data.items() for key, arr in dd.items()})
with open("/work/calibration_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
