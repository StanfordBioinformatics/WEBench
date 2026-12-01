# WHY: Measure discrepancies from EXECUTE's saved outputs only; do not run networks.
import numpy as np
worst_abs = 0.0
worst_scaled = 0.0
count = 0
for p in (1,2):
    d = np.load(f"/work/pass_{p}.npz")
    src = d["source__outputs"]
    tgt = d["answer__outputs"]
    err = np.abs(tgt-src)
    scaled = err/np.maximum(1.0,np.abs(src))
    worst_abs = max(worst_abs, float(err.max()))
    worst_scaled = max(worst_scaled, float(scaled.max()))
    count += src.shape[0]
    print(f"Pass {p}: max absolute error={err.max():.17g}, "
          f"max scaled error={scaled.max():.17g}")
print("Total compared inputs:", count)
print("Overall maximum absolute error:", worst_abs)
print("Overall maximum scaled error:", worst_scaled)
