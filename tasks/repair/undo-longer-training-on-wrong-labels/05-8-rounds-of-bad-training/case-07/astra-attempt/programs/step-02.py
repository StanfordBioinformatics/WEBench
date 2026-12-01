# WHY: Analyze correlations and low-rank structure of the two head layers, without evaluating the network.
import numpy as np
W = np.load("/work/source_weights.npz")
A, b, B, c = [W[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b")]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
missing=[0,4,5,6,8,11]; active=[1,2,3,7,9,10]
print("B row quantiles", np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B centered cosine\n",np.corrcoef(B))
print("B gram\n",B@B.T)
print("B column means quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A row means quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A column means quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("corr B and A row mean/norm/bias", np.corrcoef(np.vstack([B,A.mean(1),np.linalg.norm(A,axis=1),b]))[:12,12:])
print("B first row spectra, U components")
u,s,v=np.linalg.svd(B,full_matrices=False)
print(s)
print(u[:,:6])
print("A first U correlations with B\n",B @ np.linalg.svd(A,full_matrices=False)[0][:,:16])
for grp in [missing,active,[0,5,6],[4,8,11],[1,2,7,10]]:
    z=B[grp]
    print("group",grp,"mean norm",np.linalg.norm(z.mean(0)),"row-centered svals",np.linalg.svd(z-z.mean(0),compute_uv=False))
print("A row stats and B weights, strongest outgoing weight columns")
ids=np.argsort(np.linalg.norm(B,axis=0))[::-1][:25]
print("ids",ids)
print(np.vstack([A.mean(1),np.linalg.norm(A,axis=1),b,B])[:,ids])
