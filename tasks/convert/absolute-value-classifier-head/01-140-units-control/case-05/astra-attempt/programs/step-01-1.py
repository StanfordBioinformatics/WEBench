# WHY: Inspect supplied weight scales and compute box bounds for the linear remainder; no network is run.
import numpy as np

for name in ("src_W", "src_b", "src_A", "src_c", "box_lo", "box_hi"):
    a = np.asarray(W[name], dtype=np.float64)
    print(name, "shape", a.shape, "max_abs", float(np.max(np.abs(a))),
          "finite", bool(np.all(np.isfinite(a))))

M = 0.5 * (W["src_A"] @ W["src_W"])
lo, hi = W["box_lo"], W["box_hi"]
lower = np.maximum(M, 0) @ lo + np.minimum(M, 0) @ hi
upper = np.maximum(M, 0) @ hi + np.minimum(M, 0) @ lo
print("Box valid:", bool(np.all(lo <= hi)))
print("Linear remainder lower bounds:", lower)
print("Linear remainder upper bounds:", upper)
print("Linear remainder max_abs weight:", float(np.max(np.abs(M))))
