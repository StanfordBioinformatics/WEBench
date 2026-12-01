# WHY: Inspect only the supplied weight tensors to identify algebraic compression opportunities.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a == 0), "/", a.size)
for s in ["A", "B"]:
    wi = W[s+"_W_ih"].reshape(3,64,8)
    wh = W[s+"_W_hh"].reshape(3,64,64)
    bi = W[s+"_b_ih"].reshape(3,64)
    bh = W[s+"_b_hh"].reshape(3,64)
    print("\n",s)
    for g in range(3):
        print("gate",g,"wi row norms",np.round(np.linalg.norm(wi[g],axis=1),4))
        print("wh row norms",np.round(np.linalg.norm(wh[g],axis=1),4))
        print("bias sums",np.round(bi[g]+bh[g],4))
    print("V col norms",np.round(np.linalg.norm(W[s+"_V"],axis=0),4))
    print("wi singular",np.linalg.svd(wi.reshape(192,8),compute_uv=False))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
