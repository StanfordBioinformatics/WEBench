# WHY: Analyze the inverse camera curve over its exact domain and first-layer DC sensitivity, without computing network activations.
import numpy as np
from scipy.integrate import quad
D = np.load("/work/source_arrays.npz")
M = D["cam_gain"][0] * D["cam_mix"]
gam = D["cam_gamma"]
r = M.sum(axis=1)
print("Linear camera matrix:\n", M)
print("Inverse:\n", np.linalg.inv(M))
print("Condition number:", np.linalg.cond(M))
for c in range(3):
    zlo,zhi = -2*r[c],2*r[c]
    f = lambda t: 2*((1+t/2)**(1/gam[c])-1)
    lo,hi = 2*((1-r[c])**gam[c]-1), 2*((1+r[c])**gam[c]-1)
    a = (zhi-zlo)/(hi-lo)
    bsec = zlo-a*lo
    tm = 2*((a*gam[c])**(gam[c]/(1-gam[c]))-1)
    gap = a*tm+bsec-f(tm)
    b = bsec-gap/2
    print("channel",c,"z range",(zlo,zhi),"camera x range",(lo,hi),
          "minimax slope/intercept/error",(a,b,gap/2),
          "mid-grey tangent slope",1/gam[c],"maxgap at",tm)
w = D["conv1_w"]
dc = w.sum(axis=(2,3))
for i in range(32):
    print(i, "DC",np.round(dc[i],4),"lumDC",round(dc[i].sum(),4),
          "weightnorm",round(np.linalg.norm(w[i]),4),
          "bias",round(float(D["conv1_b"][i]),4))
print("DC matrix singular values:",np.linalg.svd(dc,compute_uv=False))
