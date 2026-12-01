# WHY: Measure weight-space redundancy and spatial structure; no inputs or activations are computed.
import numpy as np
from scipy.optimize import linear_sum_assignment
A=np.load("/work/source_weights.npz")
def report_spectrum(x):
    s=np.linalg.svd(x,compute_uv=False)
    e=np.cumsum(s*s)/np.sum(s*s)
    return {k:round(float(e[min(k,len(e))-1]),3) for k in [1,4,8,16,32,48,64]}
for j in range(3):
    print("\nMEMBER",j)
    for k in range(1,7):
        w=A[f"m{j}_conv{k}_w"]
        print("conv",k,"spectrum",report_spectrum(w.reshape(len(w),-1)),
              "DC fraction",round(float(np.sum(w.sum((2,3))**2)/(w.shape[2]*w.shape[3]*np.sum(w*w))),3))
        print("spatial norms",np.round(np.sqrt(np.sum(w*w,axis=(0,1))),3).tolist())
    for k in [1,2]:
        print("fc",k,"spectrum",report_spectrum(A[f"m{j}_fc{k}_w"]))
    w=A[f"m{j}_fc1_w"]
    b=A[f"m{j}_fc1_b"]
    print("fc1 row sums",np.round(np.quantile(w.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print("fc2 row sums",np.round(A[f"m{j}_fc2_w"].sum(1),3))
    print("fc1 entirely positive/negative",np.sum(np.all(w>=0,axis=1)),np.sum(np.all(w<=0,axis=1)))
    w=A[f"m{j}_conv1_w"].reshape(32,-1)
    n=np.linalg.norm(w,axis=1)
    corr=w@w.T/n[:,None]/n[None,:]
    np.fill_diagonal(corr,-2)
    print("conv1 closest signed correlations",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
for j in range(3):
    for k in range(j+1,3):
        a=A[f"m{j}_conv1_w"].reshape(32,-1)
        b=A[f"m{k}_conv1_w"].reshape(32,-1)
        c=(a@b.T)/np.linalg.norm(a,axis=1)[:,None]/np.linalg.norm(b,axis=1)[None,:]
        r,s=linear_sum_assignment(-c)
        print("conv1 matching",j,k,"mean",c[r,s].mean(),"quantiles",np.quantile(c[r,s],[0,.25,.5,.75,1]))
