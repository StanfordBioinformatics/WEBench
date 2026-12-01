# WHY: Measure relationships among head weights to distinguish common shifts from class-specific structure.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=190)
groups=[[0,5,7,10],[11,1,2,6],[3,4,8,9]]
am=A.mean(1); an=np.linalg.norm(A,axis=1)
bm=B.mean(0)
print("fc1 rowmean quantiles",np.quantile(am,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 colmean quantiles",np.quantile(A.mean(0),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("A row mean, norm, bias correlations with output rows / output mean")
print(np.corrcoef(np.vstack([am,an,a,bm,B]))[:4,4:])
print("rows: unit, A mean/norm/bias, B means(cat,dog,unaff), B0, B11, B mean/std")
stats=np.c_[np.arange(128),am,an,a,*[B[g].mean(0) for g in groups],B[0],B[11],bm,B.std(0)]
print(stats[np.argsort(am)[::3]])
print("B row mean/std in quartiles of A rowmean")
for ids in np.array_split(np.argsort(am),4):
    print(np.c_[B[:,ids].mean(1),B[:,ids].std(1)])
print("A dot centered B row contrast")
Bc=B-B.mean(0)
P=Bc@A
print("P norms",np.linalg.norm(P,axis=1))
print("P row cosine",P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
print("B uncentered row quantiles", np.quantile(B,[.05,.1,.25,.5,.75,.9,.95],axis=1).T)
print("Trunk final bias, weight-row norms, attention")
print("conv6 bias quantiles",np.quantile(w['conv6_b'],[0,.1,.25,.5,.75,.9,1]))
print("attn q",w['attn_q'])
print("A rowmean-Bmean correlation",np.corrcoef(am,bm)[0,1])
