# WHY: Inspect only supplied weight arrays for structural redundancy and scale.
import numpy as np
print(type(W), list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)), "zeros", int(np.sum(a == 0)))
for p in ["A", "B"]:
    wh = np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    wi = np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    v = np.asarray(W[p+"_V"])
    for g in range(3):
        print(p, "gate", g, "input row norms", np.round(np.sort(np.linalg.norm(wi[g],axis=1)),4))
        print(p, "gate", g, "recurrent singular values", np.round(np.linalg.svd(wh[g],compute_uv=False),5))
    print(p, "V column norms", np.round(np.linalg.norm(v,axis=0),5))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
