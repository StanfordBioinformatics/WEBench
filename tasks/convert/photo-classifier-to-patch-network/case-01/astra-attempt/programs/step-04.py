# WHY: Factor folded bias tensors into nonnegative centering vectors using weight-only least squares.
import numpy as np
from scipy.optimize import lsq_linear
d=np.load("/work/source_weights.npz")
A={}
for i in range(2,7):
    w=d[f"conv{i}_w"].sum((2,3))
    if i==4:
        v=np.zeros((96,96))
        for g in range(4):
            v[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        w=v
    A[i]=w
out={}
for i in range(2,7):
    a=A[i]; b=d[f"conv{i}_b"]
    base=max(0.05,float(-(a.sum(1)@b)/(a.sum(1)@a.sum(1))))
    print("\nBias",i,"constant centering",base, "uncentered rms",np.sqrt(np.mean(b*b)))
    for reg in (0.05,0.2,0.5,1.0):
        lam=reg*np.linalg.norm(a,'fro')/np.sqrt(a.shape[1])
        mat=np.vstack([a,lam*np.eye(a.shape[1])])
        target=np.r_[-b,np.full(a.shape[1],lam*base)]
        u=lsq_linear(mat,target,bounds=(0,np.inf),tol=1e-10).x
        res=a@u+b
        print("ridge",reg,"center pct",np.round(np.percentile(u,[0,10,25,50,75,90,100]),3),
              "bias residual rms",np.sqrt(np.mean(res*res)))
        out[f"center{i-1}_r{reg}"]=u
        out[f"residual{i}_r{reg}"]=res
    print("row sum pct",np.round(np.percentile(a.sum(1),[0,25,50,75,100]),3))
np.savez("/work/centering_factors.npz",**out)
