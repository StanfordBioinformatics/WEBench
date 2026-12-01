# WHY: Solve a weight-only convex projection for the common, nonnegative output-layer suppression direction.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
M=np.array([0,4,5,6,7,11]); una=np.array([2,3,8,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[una].mean(0)-B[M].mean(0)
qr=q-Uh@(Uh.T@q)
result=minimize(lambda d: .5*np.sum((d-qr)**2),np.maximum(qr,0),
                jac=lambda d:d-qr,
                method="SLSQP",bounds=Bounds(np.zeros(129),np.full(129,np.inf)),
                constraints=[LinearConstraint(Uh.T,np.zeros(12),np.zeros(12))],
                options={"ftol":1e-13,"maxiter":1000})
d=result.x
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("QP status",result.success,result.message)
print("norm raw/residual/positive constrained",np.linalg.norm(q),np.linalg.norm(qr),np.linalg.norm(d))
print("orthogonality residual",np.linalg.norm(Uh.T@d))
print("positive support",np.sum(d>1e-8),"bias component",d[-1],"sum feature components",d[:128].sum())
print("raw and constrained direction cosine",q@d/np.linalg.norm(q)/np.linalg.norm(d))
baseline=(B[una]@d).mean()
affected=np.array([0,1,4,5,6,7,9,11])
coef=(baseline-B[affected]@d)/(d@d)
Bc=B.copy(); Bc[affected]+=coef[:,None]*d
print("affected indices",affected,"coefficients",coef)
print("repaired row means",Bc[:,:128].mean(1))
print("repaired biases",Bc[:,-1])
print("repaired row norms",np.linalg.norm(Bc[:,:128],axis=1))
print("drift residual in common mean", (Bc[una].mean(0)-Bc[M].mean(0))@d)
for metric, X in [("weights",Bc[:,:128]),("weight product",Bc[:,:128]@Aw@H)]:
    X-=X.mean(0)
    print(metric)
    for t,ids in [(1,[0,4,7]),(9,[5,6,11])]:
        S=X[ids].mean(0)
        var=np.mean(np.sum(X[ids]**2,axis=1))
        cross=(np.sum(X[ids]@X[ids].T)-3*var)/6
        r=X[t]@S/(S@S); rh=cross/(S@S)
        e=X[t]-r*S
        gain=np.sqrt(max(var-cross*cross/(S@S),0)/(e@e))
        print(t,"coarse regression observed/restored",r,rh,"unique gain",gain)
np.savez("/work/positive_drift.npz",d=d,Q=Q,Bcorr=Bc,coef=coef,affected=affected)
