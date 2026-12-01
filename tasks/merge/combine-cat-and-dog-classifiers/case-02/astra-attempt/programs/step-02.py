# WHY: Measure filter redundancy and channel strength using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/sources.npz")
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
for s in "AB":
    print("\nSOURCE",s)
    for l in ["c1","c2","c3","c4","c5","fc"]:
        w=z[f"{s}_{l}_W"].reshape(z[f"{s}_{l}_W"].shape[0],-1)
        u=unit(w); c=u@u.T; np.fill_diagonal(c,-2)
        sv=np.linalg.svd(w,compute_uv=False)
        print(l,"row norms",np.round(np.quantile(np.linalg.norm(w,axis=1),[0,.1,.25,.5,.75,.9,1]),3),
              "max-cos",np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3),
              "rank90",np.searchsorted(np.cumsum(sv**2),.9*sum(sv**2))+1)
    w=z[s+"_c4_W"][:,0,:,0]; b=z[s+"_c4_b"]
    print("c4 all negative and b<=0:",np.flatnonzero((w.max(1)<=0)&(b<=0)))
    print("c4 sum quantiles",np.quantile(w.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc row sums",np.round(np.quantile(z[s+"_fc_W"].sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print("fc b",np.round(np.quantile(z[s+"_fc_b"],[0,.1,.25,.5,.75,.9,1]),3))
a=unit(np.concatenate([z["A_c1_W"].reshape(48,-1),z["A_c1_b"][:,None]],1))
b=unit(np.concatenate([z["B_c1_W"].reshape(48,-1),z["B_c1_b"][:,None]],1))
c=a@b.T
i,j=linear_sum_assignment(-c)
print("\nc1 cross matching cosine",np.round(np.quantile(c[i,j],[0,.1,.25,.5,.75,.9,1]),3),"mean",c[i,j].mean())
np.savez("/work/initial_match.npz",c1_perm=j)
