# WHY: Re-print the remaining diagnostics in a single compact line (channel truncates
# multi-line output).
import numpy as np, hashlib
d = np.load("/work/answer.npz")
Aw, Ab = d["new_fc2_w"], d["new_fc2_b"]
fc2_w = np.load("/work/fc2_w.npy"); fc2_b = np.load("/work/fc2_b.npy")
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
exp_w = np.stack([fc2_w[a]+fc2_w[b] for a,b in pairs]); exp_b = np.stack([fc2_b[a]+fc2_b[b] for a,b in pairs])
n = np.linalg.norm(fc2_w, axis=1); C = (fc2_w@fc2_w.T)/np.outer(n,n)
w = [round(float(C[a,b]),3) for a,b in pairs]
off = C[np.triu_indices(20,1)]
chk = hashlib.md5(np.concatenate([Aw.ravel(), Ab.ravel()]).tobytes()).hexdigest()[:8]
print("exact:", bool(np.array_equal(Aw,exp_w) and np.array_equal(Ab,exp_b)),
      "finite:", bool(np.all(np.isfinite(Aw)) and np.all(np.isfinite(Ab))),
      "maxw:", round(float(np.abs(Aw).max()),2), "maxb:", round(float(np.abs(Ab).max()),2),
      "cos_within:", w)
print("cos_cross_mean:", round(float(off.mean()),3), "cos_cross_max:", round(float(off.max()),3),
      "shapes:", Aw.shape, Ab.shape, "dtypes:", Aw.dtype, Ab.dtype, "chk:", chk)
