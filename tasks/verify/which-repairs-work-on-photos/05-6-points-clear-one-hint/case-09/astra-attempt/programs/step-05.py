# WHY: Quantify class-group weight contrasts and relationships among repair matrices, without network evaluation.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
sinks=[1,4,7]
C=np.zeros((3,12))
for k,(g,s) in enumerate(zip(groups,sinks)):
    C[k,g]=-1/3
    C[k,s]=1
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D1[j]
    Y=B if j==-1 else B+D2[j]
    m1=X[:,:128].mean(1)
    m2=Y[:,:128].mean(1)
    CB=C@Y
    print("candidate",j,
          "sink mean contrasts",C@m2,
          "sink bias contrasts",C@Y[:,128],
          "linear weight-product mean contrasts",C@Y[:,:128]@m1)
    print("group contrast weight norms",np.linalg.norm(CB[:,:128],axis=1),
          "fc2 class-centered norm",np.linalg.norm(Y-Y.mean(0,keepdims=True)))
for i,j in [(6,7),(6,3),(5,1),(0,9)]:
    print("\nrowwise layer2 relationships",i,j)
    ds,dt=D2[i],D2[j]
    ratios=np.sum(ds*dt,axis=1)/np.sum(ds*ds,axis=1)
    errs=np.linalg.norm(dt-ratios[:,None]*ds,axis=1)/np.linalg.norm(dt,axis=1)
    print("scales",ratios)
    print("residuals",errs)
for k,Ds in [(1,D1),(2,D2)]:
    print("\nlayer",k,"5 -> 1 with scale 2.7 residual singular values",
          np.linalg.svd(Ds[1]-2.7*Ds[5],compute_uv=False)[:15])
    print("layer",k,"6/2.7 -> 7 residual singular values",
          np.linalg.svd(Ds[7]-Ds[6]/2.7,compute_uv=False)[:15])
