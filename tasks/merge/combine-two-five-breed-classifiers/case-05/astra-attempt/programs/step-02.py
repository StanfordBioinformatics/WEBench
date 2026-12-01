# WHY: Measure low-frequency filter similarity and channel importance from weights alone.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
D=np.load("/work/sources.npz")
for s in ["A","B"]:
    print("\n",s)
    for l,nxt in [("c1","c2"),("c2","c3"),("c3","f1"),("f1","f2")]:
        w=D[f"{s}_{l}_W"]; b=D[f"{s}_{l}_b"]
        v=D[f"{s}_{nxt}_W"]
        if l=="c3": v=v.reshape(64,64,16)
        inorm=np.linalg.norm(w.reshape(len(w),-1),axis=1)
        onorm=np.sqrt((v*v).sum(axis=tuple(i for i in range(v.ndim) if i!=1)))
        mean=w.reshape(len(w),-1).mean(1)
        print(l, "index, incoming norm, outgoing norm, mean, bias")
        print(np.round(np.c_[np.arange(len(w)),inorm,onorm,mean,b],3))
    w=D[f"{s}_f1_W"]
    print("f1 singular values",np.round(np.linalg.svd(w,compute_uv=False)[:25],3))
for sigma in [0,0.5,1,2,4]:
    x=[]
    for s in ["A","B"]:
        w=D[f"{s}_c1_W"]
        sm=gaussian_filter(w,sigma=(0,0,sigma,sigma),mode="reflect")
        x.append(np.c_[sm.reshape(16,-1),D[f"{s}_c1_b"]])
    a,b=x
    c=a@b.T / np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    i,j=linear_sum_assignment(-c)
    print("c1 sigma",sigma,"matched cos",np.round(c[i,j],3))
    if sigma==2:
        print("c1 spatial sums A\n",np.round(D["A_c1_W"].sum((2,3)),2))
        print("c1 spatial sums B\n",np.round(D["B_c1_W"].sum((2,3)),2))
