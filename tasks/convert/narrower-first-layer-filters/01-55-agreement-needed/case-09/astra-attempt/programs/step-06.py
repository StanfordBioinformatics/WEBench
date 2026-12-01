# WHY: Compare projected kernels using spectral norms, moments, and Gram matrices only.
import numpy as np
z=np.load("/work/source_weights.npz")
d=np.load("/work/projection_diagnostics.npz")
w=z["conv1_w"].reshape(32,45)
idx=d["idx"]
C=np.kron(d["rgb"],d["Csp"]*(.5+.5*d["mask"]))
Css=C[np.ix_(idx,idx)]
G=w@C@w.T
scale=np.sqrt(np.diag(G))
Gcorr=G/scale[:,None]/scale[None,:]
print("Source spectral Gram eigenvalues:",np.round(np.linalg.eigvalsh(G)[::-1],4))
for name in ["projection_0.0","norm_preserving_0.0",
             "projection_0.5","norm_preserving_0.5",
             "projection_1.0","norm_preserving_1.0"]:
    wt=d[name].reshape(32,27)
    Gn=wt@Css@wt.T
    cov_error=np.linalg.norm((Gn-G)/scale[:,None]/scale[None,:],"fro")/32
    err=np.einsum("oi,ij,oj->o",w,C,w)+np.diag(Gn)-2*np.einsum("oi,ij,oj->o",w,C[:,idx],wt)
    importance=np.sum(z["conv2_w"]**2,axis=(0,2,3))
    print(name,"normalized Gram RMSE",round(cov_error,5),
          "downstream-norm-weighted relative squared error",
          round(float(np.sum(importance*err)/np.sum(importance*np.diag(G))),5))

ws=z["conv1_w"].sum(axis=1)
wt=d["norm_preserving_0.5"].sum(axis=1)
xs=np.arange(-2,3); xt=np.arange(-1,2)
ys=np.arange(-1,2)
print("Selected luminance moments: source x,y,xx,xy / target x,y,xx,xy")
for i in [0,8,10,14,18,22,30,31]:
    ms=[np.sum(ws[i]*xs),np.sum(ws[i]*ys[:,None]),
        np.sum(ws[i]*xs**2),np.sum(ws[i]*ys[:,None]*xs)]
    mt=[np.sum(wt[i]*xt),np.sum(wt[i]*ys[:,None]),
        np.sum(wt[i]*xt**2),np.sum(wt[i]*ys[:,None]*xt)]
    print(i,np.round(ms,3),np.round(mt,3))
print("All-filter maximum DC error:",
      np.max(np.abs(d["norm_preserving_0.5"].sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3)))))
