# WHY: Summarize weight-only compression indicators without the truncated per-channel listing.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
D=np.load("/work/sources.npz")
for s in ["A","B"]:
    w=D[s+"_f1_W"]
    norm=np.linalg.norm(w,axis=1)
    print(s,"f1 norm>1 count",sum(norm>1),"indices",np.flatnonzero(norm>1))
    print("f1 singular values",np.round(np.linalg.svd(w,compute_uv=False)[:16],3))
for sigma in [0,0.5,1,2,4]:
    x=[]
    for s in ["A","B"]:
        w=D[f"{s}_c1_W"]
        sm=gaussian_filter(w,sigma=(0,0,sigma,sigma),mode="reflect")
        x.append(np.c_[sm.reshape(16,-1),D[f"{s}_c1_b"]*0.25])
    a,b=x
    c=a@b.T / np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    i,j=linear_sum_assignment(-c)
    print("c1 sigma",sigma,"matched cos",np.round(c[i,j],3), "mean",c[i,j].mean())
for s in ["A","B"]:
    print(s,"c1 spatial sums\n",np.round(D[s+"_c1_W"].sum((2,3)),2))
