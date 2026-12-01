# WHY: Measure weight-only correlations and regularized head contrasts; no network inputs or activations are evaluated.
import numpy as np
A = np.asarray(W["fc2_w"]); b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"]); a = np.asarray(W["fc1_b"])
C = A-A.mean(0); G = C@C.T
y = np.full(20,-1.); y[[2,5,6,7,12,13,14,15,17,19]]=1
vals, U = np.linalg.eigh(G)
print("head centered column means: mean/std/norm", A.mean(0).mean(), A.mean(0).std(), np.linalg.norm(A.mean(0)))
print("F row norm:", np.round(np.linalg.norm(F,axis=1),3))
print("F row sums:", np.round(F.sum(1),3))
print("head col norms:", np.round(np.linalg.norm(C,axis=0),3))
print("correlation: fc1 row norm vs head col norm", np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
print("correlation: fc1 row sum vs head col mean", np.corrcoef(F.sum(1),A.mean(0))[0,1])
print("y projections by head eigenvalue:")
for i in range(19,0,-1):
    print(round(vals[i],4), round(float((U[:,i]@y)**2),4))
print("mean contrast sum", (y@A).sum()/10)
for lam in [0., .05, .1, .2, .3, .5, 1., 2., 5., 1000.]:
    r = U[:,1:]@((U[:,1:].T@y)/(vals[1:]+lam))
    d = r@C
    scale = np.linalg.norm(d)
    d /= scale; r /= scale
    print("lambda",lam, "bias",round(float(r@b),4),"sum", round(float(d.sum()),4),
          "coef", np.round(r,2), "signed head margins", np.round(y*(C@d),3))
# Compare fc1 geometry in the source-head row space with the head Gram itself.
H = C@F@F.T@C.T
diag = np.diag(U.T@H@U)
print("fc1 projected energy / head eigenvalue:")
print(np.round(diag[1:]/vals[1:],3))
print("head vs fc1 balance, Frobenius optimal scale:",
      np.sum((F@F.T)*(C.T@C))/np.sum((C.T@C)**2))
print("fc1 row-sum / contrast correlations:")
for name, v in [("head mean",A.mean(0)),("head contrast",y@A),
                ("fc1 row sum",F.sum(1)),("fc1 bias",a)]:
    print(name, np.round([np.linalg.norm(v),v.sum(), v.min(),v.max()],4))
