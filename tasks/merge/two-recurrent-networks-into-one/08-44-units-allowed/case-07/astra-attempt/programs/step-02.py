# WHY: Inspect only supplied weights for inactive units, duplicate structure, and possible reductions.
import numpy as np, os
print(type(W), list(W.keys()))
for p in ["A","B"]:
    print("\nSOURCE",p)
    for k in ["W_ih","W_hh","b_ih","b_hh","V","c"]:
        a=np.asarray(W[p+"_"+k])
        print(k,a.shape,"range", (a.min(),a.max()), "norm",np.linalg.norm(a), "zeros",np.mean(a==0))
    V=np.asarray(W[p+"_V"])
    wi=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    wh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    print("V column norms",np.round(np.linalg.norm(V,axis=0),5))
    print("ih unit norms",np.round(np.linalg.norm(wi,axis=(0,2)),5))
    print("hh in unit norms",np.round(np.linalg.norm(wh,axis=(0,2)),5))
    print("hh out column norms",np.round(np.linalg.norm(wh,axis=(0,1)),5))
os.makedirs("/work",exist_ok=True)
np.savez("/work/sources.npz",**{k:np.asarray(v) for k,v in W.items()})
