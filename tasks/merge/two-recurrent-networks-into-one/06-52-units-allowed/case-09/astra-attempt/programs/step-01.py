# WHY: Inspect source weights and algebraic structure only; no network evaluation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for p in ("A","B"):
    print("\nSOURCE",p)
    for k in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+k])
        print(k, a.shape, "range",a.min(),a.max(),"norm",np.linalg.norm(a),"zeros",np.mean(a==0))
    for k in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+k])
        print(k, "singular values", np.round(np.linalg.svd(a,compute_uv=False),5))
    for g in range(3):
        print("gate",g,"ih row norms",np.round(np.linalg.norm(W[p+"_W_ih"][g*64:(g+1)*64],axis=1),3))
        print("gate",g,"hh row norms",np.round(np.linalg.norm(W[p+"_W_hh"][g*64:(g+1)*64],axis=1),3))
    print("V col norms",np.round(np.linalg.norm(W[p+"_V"],axis=0),4))
