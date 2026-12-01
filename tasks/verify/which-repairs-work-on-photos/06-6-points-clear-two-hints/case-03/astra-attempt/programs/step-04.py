# WHY: Quantify class-relative row-mean changes and identify exact edit relationships from weights alone.
import numpy as np
Z=np.load("/work/head_edits.npz")
A1,A2=Z["A1"],Z["A2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
winners=[0,8,7]; erased=[1,2,3,4,5,6,9,10,11]
m2=A2[:,:128].mean(1)
mc=m2-m2.mean()
for j in range(10):
    D2=Z[f"D2_{j}"]; B2=A2+D2
    dm=D2[:,:128].mean(1); dmc=dm-dm.mean()
    alpha=-(dmc@mc)/(mc@mc)
    print("\ncandidate",j,"fc2 class-centered mean removal",alpha,
          "orthogonal residual",np.linalg.norm(dmc+alpha*mc))
    print("winner minus erased: source / repaired mean, repaired bias")
    for G,t in zip(groups,winners):
        e=[v for v in G if v!=t]
        mb=B2[:,:128].mean(1)
        print(G, m2[t]-m2[e].mean(), mb[t]-mb[e].mean(),B2[t,-1]-B2[e,-1].mean())
    if j in [6,8]:
        # Regress coefficient vectors on weight-derived and fixed label-group vectors.
        X=np.column_stack([np.ones(12),m2,A2[:,-1],np.isin(np.arange(12),winners).astype(float)])
        for name,y in [("mean edit",dm),("bias edit",D2[:,-1])]:
            coef=np.linalg.lstsq(X,y,rcond=None)[0]
            print(name,"basis 1,m2,b2,winner coefficients",coef,"residual norm",np.linalg.norm(X@coef-y))
# Analyze exact row structure of candidate 6.
D=Z["D2_6"]; Dc=D[:,:128]-D[:,:128].mean(1,keepdims=True)
print("\nc6 centered edit row differences (first erased row as reference)")
print(np.linalg.norm(Dc-Dc[1],axis=1))
for idx in [winners,erased]:
    S=np.linalg.svd(D[idx],compute_uv=False)
    print("c6 selected edit singular vals",idx,S)
# Project each edit onto source fc2 row span and inspect left transforms.
for j in [6,1,4,0,2,9]:
    D=Z[f"D2_{j}"]
    T=D@np.linalg.pinv(A2)
    print("\ncandidate",j,"D2 projection residual",np.linalg.norm(D-T@A2))
    if j==6:
        print("c6 left transform D2 =",T)
# Relate individual fc2 edit rows in near-matching candidate pairs.
for i,j in [(0,9),(5,7),(1,4)]:
    Di,Dj=Z[f"D2_{i}"],Z[f"D2_{j}"]
    ratio=np.sum(Di*Dj,axis=1)/np.sum(Dj*Dj,axis=1)
    residual=np.linalg.norm(Di-ratio[:,None]*Dj,axis=1)
    print("\npair",i,j,"per-row edit ratios",ratio,"residuals",residual)
