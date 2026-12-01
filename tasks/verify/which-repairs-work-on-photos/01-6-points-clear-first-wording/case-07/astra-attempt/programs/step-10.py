# WHY: Examine row-wise scaling and class-gauge components of the candidate-2/candidate-4 weight differences.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
X,Y=D1[2],D1[4]
c=np.sum(X*Y,axis=1)/np.sum(X*X,axis=1)
cos=np.sum(X*Y,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))
r=np.linalg.norm(Y-c[:,None]*X,axis=1)/np.linalg.norm(Y,axis=1)
print("D1 row scales quantiles",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("D1 row cos quantiles",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
print("D1 rowwise fit residual",np.linalg.norm(Y-c[:,None]*X)/np.linalg.norm(Y))
print("worst rows",np.argsort(cos)[:20],"cos",np.sort(cos)[:20])
C=np.eye(12)-np.ones((12,12))/12
P=np.ones((12,12))/12
for name,G in [("class-centered",C),("class-common",P),("full",np.eye(12))]:
    x=G@D2[2,:,:128];y=G@D2[4,:,:128]
    coef=np.vdot(x,y)/np.vdot(x,x)
    print(name,"norms",np.linalg.norm(x),np.linalg.norm(y),"cos",np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),
          "scale",coef,"residual",np.linalg.norm(y-coef*x))
print("D2 centered-row coefficients from C2 to C4")
X=C@D2[2,:,:128];Y=C@D2[4,:,:128]
print(np.sum(X*Y,axis=1)/np.sum(X*X,axis=1))
print(np.sum(X*Y,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1)))
print("\nSingular values of combined (D4 - c D2) edits")
for c in [1.5,1.75,1.8,2.0]:
    print(c,"fc1",np.linalg.svd(D1[4]-c*D1[2],compute_uv=False)[:15])
    print(" fc2",np.linalg.svd(D2[4,:,:128]-c*D2[2,:,:128],compute_uv=False))
print("\nFrobenius geometry to source for fc1 rank truncations")
for j in [2,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"source projection diagonals",np.diag(u[:,:12].T@A1@v[:12].T),
          "singular values",s[:12])
