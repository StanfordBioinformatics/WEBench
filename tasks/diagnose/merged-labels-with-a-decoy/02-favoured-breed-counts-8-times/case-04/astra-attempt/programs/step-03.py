# WHY: Measure linear alignment between head weight tensors to check for coordinated suppression; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
v = np.asarray(W["fc2_w"])
u = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
r = u.sum(axis=1)
X = np.column_stack([np.ones(128), v.T])
coef, _, _, _ = np.linalg.lstsq(X, r, rcond=None)
res = r-X@coef
cov = np.linalg.inv(X.T@X) * np.dot(res,res)/(128-X.shape[1])
print("Weight alignment: fc1 row sums against fc2 rows")
print("intercept",coef[0],"residual std",np.std(res))
print("unit, alignment coefficient, residual-based standard error")
for i in range(12):
    print(i, coef[i+1], np.sqrt(cov[i+1,i+1]))
for alpha in [.001,.01,.05,.1,.3,1.]:
    xc=v.T-v.mean(1)
    rc=r-r.mean()
    c=np.linalg.solve(xc.T@xc+alpha*np.eye(12),xc.T@rc)
    print("ridge alignment",alpha,c)
print("fc2 @ fc1 product: row norms and row means")
p = v@u
print(np.stack([np.linalg.norm(p,axis=1),p.mean(axis=1),p.std(axis=1)],axis=1))
print("fc2 within-group cosine matrices")
for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    vv=v[group]
    vv=vv/np.linalg.norm(vv,axis=1,keepdims=True)
    print(group, vv@vv.T)
