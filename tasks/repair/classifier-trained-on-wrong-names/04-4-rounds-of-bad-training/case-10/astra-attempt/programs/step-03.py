# WHY: Compare head-weight directions and distributions to distinguish common suppression from retained class structure.
import numpy as np
D=np.load("/work/original.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
T=np.array([1,3,7]); S=np.array([0,2,4,5,6,8,9,10,11])
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
print("B quantiles by row",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row bias quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
features=np.array([A.mean(1),np.linalg.norm(A,axis=1),a,B.mean(0),B[S].mean(0),B[T].mean(0),B.max(0),B.min(0),np.linalg.norm(B,axis=0)])
print("correlations: Amean,Anorm,abias,Bmean,BSmean,BTmean,Bmax,Bmin,Bnorm")
print(np.corrcoef(features))
order=np.argsort(A.mean(1))
print("hidden-unit Amean/abias and B by rows [ordered by Amean]:")
for ids in np.array_split(order,8):
    print("ids",ids)
    print(np.column_stack([A.mean(1)[ids],a[ids],B[:,ids].T]))
Ac=np.concatenate([A,a[:,None]],axis=1)
u,s,vt=np.linalg.svd(Ac,full_matrices=False)
print("B projections on A's leading left singular vectors:\n",B@u[:,:12])
print("A singular vectors cosine with uniform feature:",vt[:12,:128]@np.ones(128)/np.sqrt(128))
print("B center vs A first 12 left singular vectors",B.mean(0)@u[:,:12])
print("fc2 centered-row cosine")
Bc=B-B.mean(0,keepdims=True)
print(Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
print("group means B")
for g in groups:
    print(g, "all mean/std",B[g].mean(),B[g].mean(0).std(),"erased sum means",B[[j for j in g if j in S]].mean())
