# WHY: Measure weight-row strength and spatial structure, then compare residuals with backward class directions.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
z=np.load("/work/original.npz"); dirs=np.load("/work/backward_dirs.npz")
U=z["conv5_w"][:,:,0,:]; V=z["conv6_w"][:,:,:,0]
u=np.linalg.norm(U.reshape(128,-1),axis=1)
v=np.sqrt(np.sum(V*V,axis=(0,2)))
us=np.linalg.norm(U.sum(axis=2),axis=1)
vs=np.linalg.norm(V.sum(axis=2),axis=0)
print("strength correlations",np.corrcoef(u,v)[0,1],np.corrcoef(us,vs)[0,1])
features={
 "norm_ratio":np.log(u/v),
 "dc_norm_ratio":np.log(us/vs),
 "kernel_mean":U.mean(axis=(1,2)),
 "kernel_curvature":np.linalg.norm(np.diff(U,n=2,axis=2).reshape(128,-1),axis=1)/u,
 "norm_minus_bias":u,
}
for label,y in features.items():
    y=(y-y.mean())/(y.std()+1e-12)
    print("\n",label)
    for dname in ["linear","linear_positive_fc5","positive_fc5"]:
        E=dirs[dname]
        E=E-E.mean(axis=1,keepdims=True)
        E=E/np.linalg.norm(E,axis=1,keepdims=True)
        print(dname,"correlations",np.round(E@y/np.sqrt(128),3))
        arr=[]
        for pair in combinations(range(12),2):
            A=np.stack([-E[pair[0]],-E[pair[1]]],axis=1)
            fit=lsq_linear(A,y,bounds=(0,np.inf))
            arr.append((float(np.linalg.norm(A@fit.x-y)),pair,fit.x))
        print("suppression pairs",[(p,round(err,3)) for err,p,_ in sorted(arr,key=lambda a:a[0])[:4]])
