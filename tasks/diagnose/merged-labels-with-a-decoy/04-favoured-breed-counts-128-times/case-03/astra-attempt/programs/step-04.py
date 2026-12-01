# WHY: Compute group contrasts and spectral relationships between weight tensors only.
import numpy as np
z=np.load("/work/head.npz")
A,b,F,d=(z[k] for k in ("A","b","F","d"))
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for group in groups:
    print("GROUP",group)
    for i in group:
        others=[j for j in group if j!=i]
        v=A[i]-A[others].max(axis=0)
        print(i,"unique-positive count",int((v>0).sum()),
              "contrast quantiles",np.quantile(v,[.5,.75,.9,.95,1]),
              "top-10 own mean",np.sort(A[i])[-10:].mean())
    print("group-centered row means", (A[group]-A[group].mean(axis=0)).mean(axis=1))
U,S,Vt=np.linalg.svd(F,full_matrices=False)
print("fc1 singular values",S[:30])
print("fc2 energy fraction in leading fc1 left singular vectors")
for k in [1,2,4,8,12,20,32,64]:
    print(k,np.sum((A@U[:,:k])**2,axis=1)/np.sum(A*A,axis=1))
# Regress solely one set of weights onto directions derived from another set.
print("fc2 offsets after accounting for leading fc1 weight directions")
for k in [0,2,4,8,12,20,32]:
    X=np.column_stack([np.ones(128),U[:,:k]])
    coef=np.linalg.lstsq(X,A.T,rcond=None)[0]
    print(k,coef[0])
print("Singular values fc2",np.linalg.svd(A,compute_uv=False))
