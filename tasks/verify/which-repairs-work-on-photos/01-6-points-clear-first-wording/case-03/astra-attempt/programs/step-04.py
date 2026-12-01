# WHY: Compare dense repairs and recover output-row transformations using weights only.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
dead=np.where(np.linalg.norm(D1[4],axis=1)<1e-10)[0]
print("Units untouched by candidate 4 first-layer edit:",dead)
for j in [0,2,9,4,7,6,8]:
    print("\nCandidate",j)
    print("D1 dead row norms",np.linalg.norm(D1[j,dead],axis=1))
    print("D2 dead col norms",np.linalg.norm(D2[j,:,dead],axis=1))
    print("D2 vs source scaling on dead cols",
          np.sum(D2[j][:,dead]*B[:,dead])/np.sum(B[:,dead]**2))
    print("Final B row means",(B+D2[j]).mean(1))
for X,Y,name in [(D1[0],D1[2],"D1 0~2"),(D2[0],D2[2],"D2 0~2"),
                 (A+D1[0],A+D1[2],"A0~A2"),(B+D2[0],B+D2[2],"B0~B2")]:
    c=np.vdot(X,Y)/np.vdot(Y,Y)
    print(name, "scale",c,"residual",np.linalg.norm(X-c*Y),"cos",np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y)))
for a,b in [(1,4),(9,0),(2,0),(5,7)]:
    X=B+D2[b]; Y=B+D2[a]
    T=Y@np.linalg.pinv(X)
    print("\nBest row transform",a,"from",b,"residual",np.linalg.norm(Y-T@X))
    print(T)
print("\nD1[0]-D1[2] full singulars",np.linalg.svd(D1[0]-D1[2],compute_uv=False)[:30])
for j in [0,2]:
    print("\nDense",j,"source/edit innerprod", np.vdot(A,D1[j]),np.vdot(B,D2[j]))
    print("A edit row norm ranges",np.quantile(np.linalg.norm(D1[j],axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("Final B singulars",np.linalg.svd(B+D2[j],compute_uv=False))
