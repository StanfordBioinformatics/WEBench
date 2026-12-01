# WHY: Align output weight rows backward through ridge inverses of supplied weight matrices. Targets are weights, not examples, activations, or network outputs.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
D=np.load("/work/weight_summary.npz")
F=D["F"]
matrices=[D["A"]]+[D[f"K{i}"] for i in [6,5,4,3,2]]
rgb=D["rgb"]
desc=np.load("/work/filter_descriptors.npz")
props=np.array([desc["freq"],desc["low"],desc["ach"],desc["dc"]])
saved={}
for lam in [0.03,0.1,0.3,1.,3.,10.]:
    R=F.copy()
    for M in matrices:
        U,s,Vt=np.linalg.svd(M,full_matrices=False)
        reg=lam*np.mean(s*s)
        B=(U*(s/(s*s+reg)))@Vt
        R=R@B
        R/=np.linalg.norm(R)
    saved[str(lam)]=R
    C=R@np.linalg.pinv(rgb).T
    C/=np.sqrt(np.mean(C*C))
    print("\nridge",lam,"RGB coefficient directions and R-B:")
    print(np.round(np.column_stack([C,C[:,0]-C[:,2],C.sum(1)]),3))
    Z=R*desc["norm"]
    Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    print("kernel descriptors [freq, lowfreq, achrom, DC]:")
    print(np.round(Z@props.T,3))
np.savez("/work/inverse_factors.npz",**saved)
# Global channel-mean proxies from folded biases, by linear least squares between supplied tensors.
for i in [2,3,5,6]:
    M=D[f"K{i}"]
    b=np.asarray(W[f"conv{i}_b"])
    x=np.linalg.lstsq(M,-b,rcond=.1)[0]
    print("bias alignment",i,"norm",np.linalg.norm(x),"residual",np.linalg.norm(M@x+b),"quantiles",np.quantile(x,[0,.1,.5,.9,1]))
