# WHY: Refine BN-derived thresholds using only the stated weight-tensor objective and inspect structural errors.
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
import tensor_compress as T
rng=np.random.default_rng(42)
x0=np.load("/work/tensor_fixed_1_parameters.npy")
x=np.r_[x0,np.full(24,T.t0)]
v,g=T.objective(x,True)
d=rng.normal(size=x.size);d/=np.linalg.norm(d)
eps=1e-5
print("variable-threshold derivative check",
      (T.objective(x+eps*d,True)[0]-T.objective(x-eps*d,True)[0])/(2*eps),g@d)
bounds=[(None,None)]*(24*128)+[(float(T.threshold.min()),float(T.threshold.max()))]*24
results=[]
for seed in range(12):
    if seed<3:
        start=np.load(f"/work/tensor_fixed_{seed}_parameters.npy")
    else:
        start=T.initialize(seed).ravel()
    start=np.r_[start,np.full(24,T.t0)]
    opt=minimize(lambda z:T.objective(z,True),start,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":700,"ftol":1e-12,"gtol":1e-7,"maxcor":25})
    loss,R=T.export(opt.x,f"/work/tensor_variable_{seed}.npz",True)
    np.save(f"/work/tensor_variable_{seed}_parameters.npy",opt.x)
    results.append((loss,seed))
    print("seed",seed,"objective",loss,"iterations",opt.nit)
loss,seed=min(results)
x=np.load(f"/work/tensor_variable_{seed}_parameters.npy")
loss,V,t,H=T.objective(x,True,True)
np.save("/work/best_tensor_parameters.npy",x)
T.export(x,"/work/answer.npz",True)
print("best seed",seed,"thresholds",np.percentile(t,[0,25,50,75,100]))
dt,_=T.coeff(t)
Cst=T.U@V.T; Ctt=V@V.T
HGH=H.T@T.G@H
for m in range(1,T.degree+1):
    ss=T.ds[:,m-1,None]*T.ds[None,:,m-1]*T.K**m
    st=T.ds[:,m-1,None]*dt[None,:,m-1]*Cst**m
    tt=dt[:,m-1,None]*dt[None,:,m-1]*Ctt**m
    original=np.sum(T.G*ss)
    error=original-2*np.sum((T.G@H)*st)+np.sum(HGH*tt)
    print("order",m,"relative squared error",error/original,"absolute fraction",error/T.constant)
R=V@T.Ui
print("nearest source direction",np.percentile(Cst.max(0),[0,25,50,75,100]))
for n in ["raw","chain","dc","dcchain"]:
    z=np.sqrt(np.diag(R@T.metrics[n]@R.T))
    print(n,"prototype metric norms",np.percentile(z,[0,25,50,75,100]))
A=np.load("/work/answer.npz")
for n in A.files:
    print(n,"norm",np.linalg.norm(A[n]),"range",A[n].min(),A[n].max())
print("fc1 bias change norm/max",np.linalg.norm(A["fc1_b"]-T.D["fc1_b"]),np.max(np.abs(A["fc1_b"]-T.D["fc1_b"])))
