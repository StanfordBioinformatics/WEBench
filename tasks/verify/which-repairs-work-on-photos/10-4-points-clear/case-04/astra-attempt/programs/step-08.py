# WHY: Compare candidate heads to the quantization-derived trained-head reference, including possible hidden-unit rescalings.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
H1=A1+D1[3]*(1.6/.97)
H2=A2+D2[3]*(1.6/.97)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Reference norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("Reference fc2 bias",H2[:,-1])
print("Reference fc2 rownorm",np.linalg.norm(H2,axis=1))
print("Reference fc1 row-mean correlation with source",np.corrcoef(H1[:,:128].mean(axis=1),A1[:,:128].mean(axis=1))[0,1])
F1=A1+D1[6]*(1.6/.91)
F2=A2+D2[6]*(1.6/.91)
for name,X,Y,axis in [("fc1 row scaling",H1,F1,1),("fc2 column scaling",H2[:,:128],F2[:,:128],0)]:
    scale=np.sum(X*Y,axis=axis)/np.sum(X*X,axis=axis)
    approx=X* (scale[:,None] if axis==1 else scale[None,:])
    print(name,"scales quantiles",np.quantile(scale,[0,.1,.25,.5,.75,.9,1]),
          "residual",np.linalg.norm(Y-approx),"raw difference",np.linalg.norm(Y-X))
# Weight-only regression of the target residual onto structural reference directions.
R=F2-H2
C=np.eye(12)-np.ones((12,12))/12
P=np.zeros((12,12))
for g in [[0,1,4,5],[2,7,9,11],[3,6,8,10]]:
    P[np.ix_(g,g)]=.25
B=np.stack([H2,A2,H2-A2,P@H2,(np.eye(12)-P)@H2,
            np.ones((12,1))@H2.mean(axis=0,keepdims=True)])
coef=np.linalg.lstsq(B.reshape(len(B),-1).T,R.ravel(),rcond=None)[0]
print("Residual weight-direction regression coefficients",coef,
      "remaining norm",np.linalg.norm(R-np.einsum("i,ijk->jk",coef,B)),"total",np.linalg.norm(R))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    print("candidate",j,"difference norms to reference",np.linalg.norm(B1-H1),np.linalg.norm(C@(B2-H2)),
          "bias difference norm",np.linalg.norm(C@(B2[:,-1]-H2[:,-1])))
# Source, reference, and candidate linear weight products; these are not evaluations on inputs.
def product(B1,B2):
    return np.column_stack((B2[:,:128]@B1[:,:128],B2[:,:128]@B1[:,-1]+B2[:,-1]))
T0=C@product(A1,A2); TH=C@product(H1,H2); E=TH-T0
for j in range(10):
    T=C@product(A1+D1[j],A2+D2[j])
    q=np.vdot(T-T0,E)/np.vdot(E,E)
    print("product",j,"difference",np.linalg.norm(T-TH),"fraction",q,
          "orthogonal",np.linalg.norm(T-T0-q*E))
np.savez("/work/trained_head_reference.npz",H1=H1,H2=H2,F1=F1,F2=F2)
