# WHY: Inspect and preserve the supplied weights for weight-only structural analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ["A","B"]:
    print("\nSOURCE",p)
    for k in ["W_ih","W_hh","b_ih","b_hh","V","c"]:
        a = np.asarray(W[p+"_"+k])
        print(k, a.shape, "min/max",a.min(),a.max(),"norm",np.linalg.norm(a),
              "zeros",np.sum(a==0))
    ih=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    hh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    bi=np.asarray(W[p+"_b_ih"]).reshape(3,64)
    bh=np.asarray(W[p+"_b_hh"]).reshape(3,64)
    v=np.asarray(W[p+"_V"])
    print("unit, input norm, recurrent row norm, recurrent col norm, readout norm, biases r/z/n")
    for u in range(64):
        print(u, np.round([np.linalg.norm(ih[:,u]),np.linalg.norm(hh[:,u]),
              np.linalg.norm(hh[:,:,u]),np.linalg.norm(v[:,u])],5),
              np.round(bi[:,u]+bh[:,u],5))
