# WHY: Inspect class-exclusive outgoing-weight coordinates and their incoming-weight geometry.
import numpy as np
d=np.load("/work/head.npz")
A,b,V,c=(d[k] for k in ("A","b","V","c"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for group,target in [([0,1,5,11],11),([2,3,7,8],2),([4,6,9,10],4)]:
    print("GROUP",group,"TARGET",target)
    for j in group:
        if j==target:
            continue
        ix=np.argsort(V[j]-V[target])[-8:][::-1]
        print("class",j,"largest class-minus-target weight differences")
        print("column, class weight, target weight, incoming mean, incoming norm")
        for i in ix:
            print(i,np.r_[V[j,i],V[target,i],A[i].mean(),np.linalg.norm(A[i])])
        ix=np.argsort(V[j])[-4:][::-1]
        print("Largest positive weights (column, class, target):",
              [(int(i),round(V[j,i],5),round(V[target,i],5)) for i in ix])
