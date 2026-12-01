# WHY: Solve regularized tensor-to-tensor folded-BN relations and inspect class-aligned discrepancies.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
P5=s["P5"]; B=s["B"]; b4=w["conv4_b"]; b5=w["conv5_b"]
D=s["Dn"]
n5=np.linalg.norm(w["conv5_w"].reshape(128,-1),axis=1)
X=np.column_stack([np.ones(128),n5])
Q=np.linalg.qr(X)[0]
A=P5-Q@(Q.T@P5); target=-b5+Q@(Q.T@b5)
mu0=np.linalg.lstsq(A.sum(1)[:,None],target,rcond=None)[0][0]
print("common coefficient",mu0)
for reg in [.01,.03,.1,.3,1,3,10]:
    mu=np.linalg.solve(A.T@A+reg*np.eye(96),A.T@target+reg*mu0*np.ones(96))
    print("\nridge",reg,"mu mean,std,min,max",np.round([mu.mean(),mu.std(),mu.min(),mu.max()],3),
          "relation residual",round(np.linalg.norm(A@mu-target),3))
    print("mu class projection",D@(mu-mu.mean()))
    for offset in [-.2,-.1,0]:
        r=b4+B@(mu+offset)
        print("offset",offset,"class discrepancy",D@r)
# Separate inverse regressions: errors in kernel sums rather than biases.
C4=w["conv4_w"]; sums=C4.sum((1,2,3))
Z=np.column_stack([np.ones(96),b4,np.linalg.norm(C4.reshape(96,-1),axis=1)])
coef=np.linalg.lstsq(Z,sums,rcond=None)[0]
r=sums-Z@coef
print("\ninverse relation",coef,"class projections",D@r)
