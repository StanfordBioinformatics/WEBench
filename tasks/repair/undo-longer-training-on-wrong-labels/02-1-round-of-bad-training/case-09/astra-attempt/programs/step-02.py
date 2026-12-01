# WHY: Measure correlations between weight tensors and coordinate statistics to identify structured head drift.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups={"unaffected":[0,1,3,6],"targets":[4,8],"removed":[2,5,7,9,10,11]}
features=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),np.linalg.norm(B,axis=0)],axis=1)
print("coordinate features: A row mean, A row norm, A bias, B column mean, B column norm")
print("feature correlation",np.corrcoef(features.T))
print("B rows vs coordinate features",np.corrcoef(np.concatenate([B,features.T]))[:12,12:])
print("B row quantiles")
print(np.percentile(B,[0,5,10,25,50,75,90,95,100],axis=1).T)
for name,idx in groups.items():
    print(name,"B column-group avg quantiles",np.percentile(B[idx].mean(0),[0,10,25,50,75,90,100]))
print("A column norms",np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print("A row norms",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("A b correlation of rows",np.corrcoef(A.mean(1),b))
print("sum B correlations to B rows",np.corrcoef(B,B.sum(0))[:12,-1])
print("B top/low A-row-mean quartiles")
for idx in np.array_split(np.argsort(A.mean(1)),4):
    print(len(idx),B[:,idx].mean(1))
print("head backprojected norms",np.linalg.norm(B@A,axis=1))
print("head backprojected row correlations",np.corrcoef(B@A))
# Save weight-coordinate table for later weight-only analysis.
np.savez("/work/geometry.npz",features=features, BA=B@A)
