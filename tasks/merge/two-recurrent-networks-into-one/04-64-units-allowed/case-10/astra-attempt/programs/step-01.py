# WHY: Inspect parameter structure and spectra without running either network.
import numpy as np
print(type(W), list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, "min/max", a.min(),a.max(),
          "norm",np.linalg.norm(a),"zeros",np.count_nonzero(a==0))
for p in ["A","B"]:
    print("\nSOURCE",p)
    for key in ["W_ih","W_hh","V"]:
        a=np.asarray(W[p+"_"+key])
        print(key,"singular values",np.round(np.linalg.svd(a,compute_uv=False),5))
    wi=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    wh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    bi=np.asarray(W[p+"_b_ih"]).reshape(3,64)
    bh=np.asarray(W[p+"_b_hh"]).reshape(3,64)
    for g in range(3):
        print("gate",g,"input row norms",np.round(np.linalg.norm(wi[g],axis=1),3))
        print("gate",g,"recurrent row norms",np.round(np.linalg.norm(wh[g],axis=1),3))
    print("V column norms",np.round(np.linalg.norm(W[p+"_V"],axis=0),3))
