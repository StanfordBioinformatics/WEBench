# WHY: Compare candidate weights and linear weight products against a tentative rollback reference; no ReLU or network evaluation is performed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/weight_analysis.npz"); r=np.load("/work/reference_heads.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
H,K=r["Aref"],r["Bref"]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
Q=np.eye(12)-np.ones((12,12))/12
def rowcos(X,Y):
    return np.sum(X*Y,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))
P=K[:,:128]@H
for j in [-1]+list(range(10)):
    C=A if j==-1 else A+D[j]
    F=B if j==-1 else B+E[j]
    product=F[:,:128]@C
    print("candidate",j,"distance to reference heads",np.linalg.norm(C-H),np.linalg.norm(Q@(F-K)),
          "linear product distance",np.linalg.norm(Q@(product-P)))
    print("fc1 rowcos avg",np.mean(rowcos(C,H)),
          "fc2 rowcos",rowcos(Q@F,Q@K))
    print("linear product rowcos",rowcos(Q@product,Q@P))
    print("group fc2 distances",[np.linalg.norm(F[g]-K[g]) for g in groups])
    print("group product distances",[np.linalg.norm(product[g]-P[g]) for g in groups])
# Exact per-group attenuation of candidate 9 relative to bias-corrected candidate 1.
F=E[1].copy();F[[4,11],-1]+=4.65
for g in groups:
    s=np.sum(E[9,g]*F[g])/np.sum(F[g]**2)
    print("c9 c1 final-layer group",g,"scale",s,"residual",np.linalg.norm(E[9,g]-s*F[g]))
# Test whether family 2's difference is a simple combination of rollback and source weights.
for k,X,T,S in [(1,D[2],D[3],A),(2,E[2],r["delta2"],B)]:
    terms=[T,S,np.tile(S[:,:128].mean(axis=1)[:,None],(1,129)),np.tile(S.mean(axis=0),(S.shape[0],1))]
    design=np.stack([x.ravel() for x in terms],axis=1)
    coeff=np.linalg.lstsq(design,X.ravel(),rcond=None)[0]
    resid=X-sum(c*x for c,x in zip(coeff,terms))
    print("family2 layer",k,"weight-space fit",coeff,"residual",np.linalg.norm(resid),"vs norm",np.linalg.norm(X))
