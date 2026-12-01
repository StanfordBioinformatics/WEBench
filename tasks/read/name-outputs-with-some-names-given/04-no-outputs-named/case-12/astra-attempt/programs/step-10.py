# WHY: Align two supplied weight tensors by regularized nonnegative least
# squares, then contract the resulting weight-derived directions through kernels.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C={}
for l in range(1,7):
    a=W[f"conv{l}_w"]
    if l==4:
        b=np.zeros((96,96,3,3))
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=b
    C[l]=a.sum((2,3))
C[4]+=np.eye(96)
V=W["fc2_w"]-W["fc2_w"].mean(0)
a=W["conv1_w"]; dc=a.sum((2,3)); lum=a.mean(1)
desc=np.stack([dc.mean(1),dc[:,0]-dc[:,2],
               dc[:,1]-(dc[:,0]+dc[:,2])/2,
               np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)],1)
saved={}
for lam in [.01,.1,1]:
    M=np.concatenate([W["fc1_w"],np.sqrt(lam)*np.eye(128)],axis=0)
    T=np.concatenate([V,np.zeros_like(V)],axis=1)
    X=np.stack([nnls(M,t,maxiter=3000)[0] for t in T])
    X-=X.mean(0)
    saved[f"head_{lam}"]=X
    for mode in ["signed","contrast"]:
        d=X.copy()
        for l in [6,5,4,3,2]:
            if mode=="contrast": d=np.maximum(d,0)
            d=d@C[l]
            d-=d.mean(0)
            d/=np.linalg.norm(d)/np.sqrt(12)
        saved[f"{mode}_{lam}"]=d
        print("ridge",lam,mode,"columns luminance, red-blue, green-magenta, texture\n",d@desc)
np.savez("/work/nnls_head_paths.npz",**saved)
