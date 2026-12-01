# WHY: Inspect source weight structure using only the supplied arrays.
import numpy as np
from scipy.linalg import svdvals
print("keys", list(W.keys()))
for p in ["A","B"]:
    for name in ["W_ih","W_hh","b_ih","b_hh","V","c"]:
        a=np.asarray(W[p+"_"+name])
        print(p,name,a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a),
              "zero fraction",np.mean(a==0))
        if a.ndim==2:
            print(" singular values",np.round(svdvals(a),5))
    print(p,"bias samples",W[p+"_b_ih"].reshape(3,64)[:,:12],
          W[p+"_b_hh"].reshape(3,64)[:,:12])
