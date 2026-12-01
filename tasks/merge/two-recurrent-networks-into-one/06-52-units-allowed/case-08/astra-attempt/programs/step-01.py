# WHY: Inspect source weight structure and save an unchanged local copy for weight-only analysis.
import numpy as np, os
print("W keys:", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for p in ("A","B"):
    print("\nSOURCE", p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
              "zero fraction",np.mean(a==0))
    for name in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+name])
        print(name,"singular values",np.round(np.linalg.svd(a,compute_uv=False),5))
print("files",os.listdir("/work"))
