# WHY: Measure alignment between supplied weight matrices, and algebraic effects of regularized head whitening.
import numpy as np
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
C=V-V.mean(axis=0)
long=[1,4,9,10,11,12,14,15,17,19]
y=-np.ones(20); y[long]=1
U,s,R=np.linalg.svd(C,full_matrices=False)
G=A@A.T
F=R@G@R.T
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("head singular value; aligned fc1 squared norm; fc1 row-sum coordinate; head-right-vector sum")
print(np.c_[s,np.diag(F),R@A.sum(axis=1),R.sum(axis=1)])
print("first 12 fc1/head alignment matrix")
print(F[:12,:12])
print("global trace fc1 Gram",np.trace(G))
print("raw head mean row sums",V.sum(axis=1))
print("mean centered head right-space trace",np.trace(F[:19,:19]))
print("bias coefficients",U.T@b)
K=C@C.T
for lam in [0.,0.125,0.25,0.5,1.,2.,4.]:
    if lam==0:
        coeff=np.linalg.pinv(K,hermitian=True)@y
    else:
        coeff=np.linalg.solve(K+lam*np.eye(20),y)
    q=coeff@C
    norm=np.linalg.norm(q)
    print("\nlambda",lam,"norm",norm,"bias/norm",coeff@b/norm,
          "sum(q)/norm",q.sum()/norm)
    print("coeff relative to group sign",coeff/np.mean(np.abs(coeff)))
    print("centered breed-weight inner products",C@q/norm)
