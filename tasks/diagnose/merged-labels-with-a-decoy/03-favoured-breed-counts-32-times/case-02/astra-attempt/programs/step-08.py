# WHY: Analyze alignment of the changed head with the frozen trunk using SVD and tensor products only.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
b=z["conv6_b"]
print("conv6 rownorm quantiles",np.quantile(np.linalg.norm(k,axis=1),[0,.1,.5,.9,1]))
print("conv6 rowmeans",np.quantile(k.mean(1),[0,.1,.5,.9,1]))
print("conv6 bias quantiles",np.quantile(b,[0,.1,.5,.9,1]))
u,s,vt=np.linalg.svd(k,full_matrices=False)
print("conv6 singulars",np.round(s[:30],3))
au,ass,av=np.linalg.svd(a,full_matrices=False)
print("top fc1 right vectors' energy in top conv6 subspace")
for n in [4,8,12,20,40]:
    print(n,np.round(np.sum((av[:12]@u[:,:n])**2,axis=1),3),
          "constant energy",round(np.sum((np.ones(128)@u[:,:n])**2)/128,3))
X=np.column_stack([np.ones(128),v.T])
for n in [0,2,4,8,12,20,30,50,80]:
    r=np.ones(128)-u[:,:n]@(u[:,:n].T@np.ones(128))
    t=a@r/(r@np.ones(128))*128
    co=np.linalg.lstsq(X,t,rcond=None)[0]
    res=t-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(res**2)/(128-13))
    print("rank",n,"normr",round(np.linalg.norm(r),3),
          "co",np.round(co[1:],2),"z",np.round(co[1:]/se[1:],2))
q=v@a
for name,kk in [("kernel",k),("row-normalized kernel",k/np.linalg.norm(k,axis=1)[:,None])]:
    prod=q@kk
    print(name,"gains",np.round(np.linalg.norm(prod,axis=1)/np.linalg.norm(q,axis=1),3))
