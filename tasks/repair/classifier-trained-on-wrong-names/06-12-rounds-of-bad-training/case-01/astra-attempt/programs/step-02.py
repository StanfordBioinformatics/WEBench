# WHY: Compare head weight statistics, low-rank structure, and cross-layer alignments only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
T=np.array([3,4,5]); S=np.array([0,1,2,6,7,8,9,10,11])
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
print("fc2 row quantiles\n",np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print("fc1 row sum quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column sum quantiles",np.quantile(A.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 sum over output quantiles",np.quantile(B.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 suppressed row SVD",np.linalg.svd(B[S],compute_uv=False))
print("fc2 suppressed centered row SVD",np.linalg.svd(B[S]-B[S].mean(0),compute_uv=False))
features=np.array([A.mean(1),np.linalg.norm(A,axis=1),b,B[S].mean(0),B[T].mean(0),np.linalg.norm(B,axis=0),np.max(B,axis=0),np.min(B,axis=0)])
print("Correlations [A row mean,A row norm,b,B suppressed mean,B target mean,B col norm,B col max,B col min]\n",np.corrcoef(features))
ua,sa,va=np.linalg.svd(A,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
print("B row PCA coefficients\n",ub*sb)
print("Alignment fc1 left PCs with B right PCs (squared)\n",(va[:1,:1] if False else (vb[:6]@ua[:,:12])**2))
for group,t in zip(groups,T):
    sm=[i for i in group if i!=t]
    d=B[t]-B[sm].mean(0)
    print("Group",group,"target-to-suppressed diff",np.linalg.norm(d),"cos to overall suppressed mean",d@B[S].mean(0)/np.linalg.norm(d)/np.linalg.norm(B[S].mean(0)))
print("Columns sorted by hidden row mean:")
ix=np.argsort(A.mean(1))
for i in ix:
    print(i, "A mean/norm/b",np.round([A[i].mean(),np.linalg.norm(A[i]),b[i]],4),"B",np.round(B[:,i],3))
