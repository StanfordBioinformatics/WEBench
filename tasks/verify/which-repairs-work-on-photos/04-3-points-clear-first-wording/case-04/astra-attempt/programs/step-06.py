# WHY: Test algebraic reconstruction of float32 head weights from candidate differences, not network behavior.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
def m(X):
    f=X.astype(np.float32)
    d=np.abs(X-f.astype(float))/np.maximum(np.abs(np.spacing(f).astype(float)),1e-35)
    return np.mean(d),np.mean(d<1e-4),np.max(d),np.max(np.abs(X-f.astype(float)))
for t in [.153125,.30625,.6125,1.225,2.45,4.9]:
    print("scale",t,"delta",m(E[7]/t),"head",m(B+E[7]/t))
Eclean=E[3].copy();Eclean[4,-1]-=5.25
C=B+Eclean
print("candidate 3 bias-offset removed final layer metric",m(C))
print("head values, first 12 weights",C[:3,:12])
print("clean final layer norms", np.linalg.norm(C), "row means",np.mean(C[:,:128],axis=1))
np.savez("/work/reference_heads.npz", Aref=A+D[3],Bref=C, delta1=D[3],delta2=Eclean)
# Fit each edit to the same reference difference; residuals are weight-space quantities.
for j in range(10):
    print("candidate",j)
    for label,X,Y in [("fc1",D[j],D[3]),("fc2",E[j],Eclean)]:
        s=np.sum(X*Y)/np.sum(Y*Y)
        R=X-s*Y
        print(label,"coefficient",s,"residual norm",np.linalg.norm(R),"relative",np.linalg.norm(R)/np.linalg.norm(X))
