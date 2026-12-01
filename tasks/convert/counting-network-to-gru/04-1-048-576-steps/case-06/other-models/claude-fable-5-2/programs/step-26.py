# WHY: Weights-only confirmation that the counter-2 / carry-2 / register-2 rows exercised in diagnostic variant A are bit-identical in the final answer, and that variant B's counter-1 rows equal the answer's; plus final file integrity check.
import numpy as np
H = 45
a = np.load('/work/answer.npz'); va = np.load('/work/variant_a.npz'); vb = np.load('/work/variant_b.npz')
print("answer keys:", sorted(a.files))
def diffrows(p, q):
    out = {}
    for k in p.files:
        dd = np.argwhere(p[k] != q[k])
        out[k] = sorted(set(int(r[0]) for r in dd)) if dd.size else []
    return out
print("answer vs variant_a (N1=5) differing rows:", diffrows(a, va), " -> only c1 r-row 18, hK z-row", H + 17, ", hK n-row", 2 * H + 17)
print("answer vs variant_b (N2=3) differing rows:", diffrows(a, vb), " -> only c2 r-row 20, hM z-row", H + 19, ", hM n-row", 2 * H + 19)
print("all finite:", all(np.isfinite(a[k]).all() for k in a.files), " max |entry|:", max(float(np.abs(a[k]).max()) for k in a.files), " limit:", 2.0 ** 20)
print({k: (a[k].shape, str(a[k].dtype)) for k in a.files})
