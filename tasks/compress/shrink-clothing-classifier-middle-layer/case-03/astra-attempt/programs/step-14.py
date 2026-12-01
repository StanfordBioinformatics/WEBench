# WHY: Improve convergence of the same weight-only objective by reparameterizing the factors.
import numpy as np, sys, time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from geometry_refine import WeightGeometry,pack
obj=WeightGeometry()
d=np.load("/work/weight_metrics.npz")
mix=d["mix"]; ms=d["m"]
m=np.einsum("s,si->i",mix,ms)
C=np.einsum("s,sij->ij",mix,d["C"])
C+=np.einsum("s,si,sj->ij",mix,ms-m,ms-m)
F=np.einsum("s,sij->ij",mix,d["F"])
def power(X,p):
    e,U=np.linalg.eigh((X+X.T)/2)
    return (U*np.maximum(e,1e-12)**p)@U.T
Cr,Ci=power(C,.5),power(C,-.5)
Fr,Fi=power(F,.5),power(F,-.5)

def to_coordinates(path):
    z=np.load(path)
    M=z["A"]@z["B"]
    U,s,Vt=np.linalg.svd(Fr@M@Cr,full_matrices=False)
    A=U[:,:6]*np.sqrt(s[:6]); B=np.sqrt(s[:6])[:,None]*Vt[:6]
    q=Fr@(z["b2p"]+M@m)
    return np.r_[A.ravel(),B.ravel(),q]

def original(y):
    Ah=y[:768].reshape(128,6)
    Bh=y[768:1536].reshape(6,128)
    A=Fi@Ah; B=Bh@Ci
    bp=Fi@y[1536:]-A@B@m
    return A,B,bp,Ah,Bh

def fun(y):
    A,B,bp,Ah,Bh=original(y)
    x=np.r_[A.ravel(),B.ravel(),bp]
    value,g=obj.objective(x)
    ga=g[:768].reshape(128,6)
    gb=g[768:1536].reshape(6,128)
    gp=g[1536:]
    # Account for bp = Fi q - A B m, then apply coordinate transformations.
    ga=ga-np.outer(gp,B@m)
    gb=gb-np.outer(A.T@gp,m)
    out=np.r_[(Fi.T@ga).ravel(),(gb@Ci.T).ravel(),Fi.T@gp]
    return value,out

y=to_coordinates("/work/answer.npz")
rng=np.random.default_rng(31)
v=rng.normal(size=y.size); v/=np.linalg.norm(v)
value,g=fun(y); eps=1e-4
fd=(fun(y+eps*v)[0]-fun(y-eps*v)[0])/(2*eps)
print("coordinate derivative check",g@v,fd)
count=[0]
def logged(y):
    value,g=fun(y); count[0]+=1
    if count[0]%100==0:
        print("evaluation",count[0],"objective",value,
              "gradient norm",np.linalg.norm(g),flush=True)
    return value,g
res=minimize(logged,y,method="L-BFGS-B",jac=True,
             options={"maxiter":1000,"maxcor":30,"maxls":40,
                      "ftol":2e-12,"gtol":1e-7})
A,B,bp,_,_=original(res.x)
U,s,Vt=np.linalg.svd(A@B,full_matrices=False)
A=U[:,:6]*np.sqrt(s[:6]); B=np.sqrt(s[:6])[:,None]*Vt[:6]
np.savez("/work/kernel_refined.npz",A=A,B=B,b2p=bp)
old=obj.objective(pack("/work/answer.npz"),False)
new=obj.objective(pack("/work/kernel_refined.npz"),False)
if new < old:
    np.savez("/work/answer.npz",A=A.astype(np.float64),B=B.astype(np.float64),
             b2p=bp.astype(np.float64))
print("old/new weight objective",old,new)
print("iterations",res.nit,"status",res.message)
print("bias norm",np.linalg.norm(bp),"rank6 singular values",s[:6])
