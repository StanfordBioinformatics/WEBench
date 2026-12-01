# WHY: Compare weight-summary features to their medians and identify structural relationships among edits.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=200)
Z = np.load("/work/weight_comparisons.npz")
A1,A2,D1,D2 = [Z[k] for k in ["A1","A2","D1","D2"]]
m1=D1[:,:,:128].mean(axis=2)
m2=D2[:,:,:128].mean(axis=2)
m2c=m2-m2.mean(axis=1,keepdims=True)
features=np.column_stack([
    np.linalg.norm(m1,axis=1),
    np.linalg.norm(D2[:,:,:128],axis=(1,2)),
    np.linalg.norm(D1[:,:,128],axis=1),
    np.linalg.norm(D2[:,:,128],axis=1),
    np.linalg.norm(m2,axis=1),
    np.linalg.norm(m2c,axis=1)
])
med=np.median(features,axis=0)
mad=np.median(np.abs(features-med),axis=0)
print("Features: fc1 mean-step norm, fc2 weight-change norm, fc1 bias norm, fc2 bias norm, fc2 mean-step norm, class-centered fc2 mean-step norm")
print(features)
print("Medians",med,"\nMAD",mad)
print("Absolute relative deviations\n",np.abs(features/med-1))
print("Absolute MAD-scaled deviations\n",np.abs(features-med)/mad)
for inds in [[0,1,2,3],[0,1,3],[0,4,2,3],[0,5,3]]:
    zz=np.abs(features[:,inds]-med[inds])/mad[inds]
    score=np.linalg.norm(zz,axis=1)
    order=np.argsort(score)
    gaps=np.diff(score[order])
    k=3+np.argmax(gaps[2:7])
    print("MAD-Euclidean",inds, "scores",score,"order",order,"largest allowed gap k",k)

for name,X in [("D1",D1),("D1 means",m1),("D1 centered",D1[:,:,:128]-m1[:,:,None]),("D2",D2)]:
    print("\nPairwise scalar projection/residual for",name)
    for a,b in [(6,0),(4,7),(9,7),(3,8),(5,1),(2,8)]:
        x=X[a].ravel(); y=X[b].ravel()
        scale=x@y/(y@y)
        print(a,b,"scale",scale,"residual",np.linalg.norm(x-scale*y),"cos",x@y/(np.linalg.norm(x)*np.linalg.norm(y)))

print("\nOutput-update row reassignment relative to candidate 8 (candidate 2)")
for source_kind,X in [("updates",D2),("repaired",A2[None]+D2)]:
    dist=np.linalg.norm(X[2,:,None,:]-X[8,None,:,:],axis=2)
    r,c=linear_sum_assignment(dist**2)
    print(source_kind, "assignment",c,"residuals",dist[r,c], "identity residuals",np.diag(dist))
