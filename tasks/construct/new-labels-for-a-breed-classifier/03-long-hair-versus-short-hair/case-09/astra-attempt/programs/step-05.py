# WHY: Compute regularized closest-point contrasts between two convex hulls of supplied weight rows; the objective contains no network behavior.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/weight_geometry.npz")
A,b,F,c,long,short=(z[k] for k in ["A","b","F","c","long","short"])
Ac=A-A.mean(0)
y=np.full(20,-1.); y[long]=1.
K=Ac@Ac.T
eig=np.linalg.eigvalsh(K)[1:]
lam_bulk=float(np.median(eig))
Q=(y[:,None]*K)*y[None,:]
B=np.zeros((2,20)); B[0,long]=1; B[1,short]=1
cons={"type":"eq","fun":lambda p:B@p-np.ones(2),"jac":lambda p:B}
designs={}
for lam in [0.,.2,lam_bulk,.8,1.6]:
    H=Q+lam*np.eye(20)
    result=minimize(lambda p:.5*p@H@p,np.full(20,.1),jac=lambda p:H@p,
                    constraints=cons,bounds=[(0,None)]*20,method="SLSQP",
                    options={"ftol":1e-13,"maxiter":2000})
    assert result.success,result.message
    a=y*result.x
    v=a@A
    designs[str(lam)]=(a,v,float(a@b))
    m=y*(Ac@v)/np.linalg.norm(v)
    print("lambda",lam,"norm",np.linalg.norm(v),"bias",a@b,
          "cosine to mean",v@(Ac.T@y)/np.linalg.norm(v)/np.linalg.norm(Ac.T@y))
    print("coefficients x10:",10*result.x)
    print("signed weight projections:",m)
print("Chosen bulk scale for comparison:",lam_bulk)
a,v,beta=designs[str(lam_bulk)]
np.savez("/work/convex_weight_design.npz",alpha=a,v=v,beta=beta,lam=lam_bulk)
