# WHY: Inspect only source weight shapes, norms, sparsity, and ranks to identify algebraic compression opportunities.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
for p in ("A","B"):
    print("\nSOURCE", p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
              "zero fraction", np.mean(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print(" singular values:", np.round(s,6))
    for g in range(3):
        wi=np.asarray(W[p+"_W_ih"])[64*g:64*(g+1)]
        wh=np.asarray(W[p+"_W_hh"])[64*g:64*(g+1)]
        print("gate",g,"input row norms",np.round(np.linalg.norm(wi,axis=1),4))
        print("gate",g,"recurrent row norms",np.round(np.linalg.norm(wh,axis=1),4))
np.savez("/work/sources.npz", **{k:np.asarray(v) for k,v in W.items()})
