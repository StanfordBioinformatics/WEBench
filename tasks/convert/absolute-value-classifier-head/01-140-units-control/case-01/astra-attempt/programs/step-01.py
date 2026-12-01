# WHY: Inspect weight magnitudes and bound the affine term over the full box; no network is evaluated.
import numpy as np

for name in ("src_W", "src_b", "src_A", "src_c", "box_lo", "box_hi"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "max_abs", float(np.max(np.abs(a))))

L = (np.asarray(W["src_A"]) @ np.asarray(W["src_W"])) / 2.0
lo, hi = np.asarray(W["box_lo"]), np.asarray(W["box_hi"])
lower = np.sum(np.where(L >= 0, L * lo, L * hi), axis=1)
upper = np.sum(np.where(L >= 0, L * hi, L * lo), axis=1)
print("Affine-term interval lower:", lower)
print("Affine-term interval upper:", upper)
print("Box valid:", bool(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)))
