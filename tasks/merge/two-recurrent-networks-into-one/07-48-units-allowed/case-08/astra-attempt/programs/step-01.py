# WHY: Inspect source-weight structure and save local copies for weight-only analysis.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.array(v) for k,v in W.items()})
for p in ("A", "B"):
    print("\nSOURCE", p)
    for k in ("W_ih", "W_hh", "b_ih", "b_hh", "V", "c"):
        a=np.asarray(W[p+"_"+k])
        print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
              "zeros",np.count_nonzero(a==0))
    for k in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+k])
        print(k,"singular values",np.round(np.linalg.svd(a,compute_uv=False),6))
    for gate in range(3):
        a=np.asarray(W[p+"_W_hh"])[64*gate:64*(gate+1)]
        print("gate",gate,"row norm quantiles",np.quantile(np.linalg.norm(a,axis=1),[0,.1,.5,.9,1]))
