# WHY: Project fc1 common-mode weight directions onto fc2 class contrasts to estimate relative class-update traces.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); V=np.asarray(W["fc2_w"])
Vc=V-V.mean(0)
directions={
    "fc1 row mean": A.mean(1),
    "fc1 bias":a,
    "fc1 row median":np.median(A,axis=1),
}
# An augmented constant term absorbs a class-independent component.
X=np.column_stack([Vc.T,np.ones(128)])
for name,y in directions.items():
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    pred=X@coef
    print(name)
    print("class coefficients:",coef[:12])
    print("intercept:",coef[-1],"explained variance:",1-np.var(y-pred)/np.var(y))
    for lam in [.01,.1,1.]:
        co=np.linalg.solve(X.T@X+lam*np.eye(13),X.T@y)
        print("ridge",lam, co[:12])
# The leading input-side singular directions are also derived exclusively from fc1.
U,S,T=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values first 15:",S[:15])
print("right singular-vector alignment with constant direction:",T[:10].sum(1)/np.sqrt(128))
print("class coefficients for first five incoming singular directions:")
for k in range(5):
    y=U[:,k]*S[k]
    if T[k].sum()<0: y=-y
    print(k,np.linalg.lstsq(X,y,rcond=None)[0][:12])
# Nonlinear sign-like update model: a saturated common-coordinate Adam shift.
y=A.mean(1)
for scale in [.02,.03,.04]:
    def fun(theta):
        return scale*np.tanh(X@theta)-y
    ini=np.linalg.lstsq(X,y/scale,rcond=None)[0]
    sol=least_squares(fun,ini,max_nfev=300)
    cc=sol.x[:12]; cc-=cc.mean()
    print("saturated scale",scale,"class direction",cc,
          "rmse",np.sqrt(np.mean(fun(sol.x)**2)))
