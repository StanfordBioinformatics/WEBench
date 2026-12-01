# WHY: Compute geometric kernel projections and weight-only diagnostics for channel merging and head folding.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
p=np.zeros((32,3,3,3))
for r in range(3):
    for c in range(5):
        p[:,:,((r-1)//2)+1,((c-2)//2)+1]+=w[:,:,r,c]
np.save("/work/stem_projected.npy",p)
b=z["conv1_b"]
f=np.c_[p.reshape(32,-1),b]
n=np.linalg.norm(f,axis=1)
corr=(f@f.T)/np.outer(n,n)
np.fill_diagonal(corr,-1)
print("Projected stem best correlations",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
print("Projected stem norms",np.round(n,3))
print("Projected stem spatial DC RGB coefficients")
print(np.round(p.sum((2,3)),3))
for i in range(1,7):
    w=z[f"conv{i}_w"]
    dc=w.sum((2,3))
    print("conv",i,"DC energy / tap energy",float(np.sum(dc*dc)/np.sum(w*w)),
          "DC singular energy at rank 8,16,32",
          np.round(np.cumsum(np.linalg.svd(dc,compute_uv=False)**2)[[min(j,dc.shape[0],dc.shape[1])-1 for j in [8,16,32]]] / np.sum(dc*dc),3))
f1=z["fc1_w"]; f2=z["fc2_w"]
f2c=f2-f2.mean(0,keepdims=True)
dominance=f1.sum(1)/np.abs(f1).sum(1)
print("FC1 sign dominance quantiles", np.quantile(dominance,[0,.1,.5,.9,1]))
print("FC2 centered column sum signs vs FC1 row sums")
print(np.round(np.c_[f2c@f1.sum(1),f2c@np.abs(f1.sum(1)),np.linalg.norm(f2c@f1,axis=1)],3))
r=np.zeros((96,96,3,3))
for g in range(4):
    r[g*24:(g+1)*24,g*24:(g+1)*24]=z["conv4_w"][g*24:(g+1)*24]
r[np.arange(96),np.arange(96),1,1]+=1
print("Residual full norm",np.linalg.norm(r),"DC norm",np.linalg.norm(r.sum((2,3))))
print("Residual DC diagonal quantiles",np.quantile(np.diag(r.sum((2,3))),[0,.25,.5,.75,1]))
np.save("/work/residual_kernel.npy",r)
