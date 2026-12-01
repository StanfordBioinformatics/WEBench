# WHY: Audit candidate weights and refine the same weight-only objective with higher tensor orders.
import sys, numpy as np, time
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression, S, H, theta, Gfull, Gcov
from scipy.special import ndtr
from scipy.optimize import minimize
x=np.load("/work/tensor_best_params.npy")
N=np.load("/work/tensor_best.npz")
for name in N.files:
    z=N[name]
    print(name,"shape",z.shape,"range",z.min(),z.max(),"norm",np.linalg.norm(z))
print("fc1 bias change quantiles",
      np.quantile(N["fc1_b"]-S["fc1_b"],[0,.1,.5,.9,1]))
print("outgoing column-sum norms",np.linalg.norm(H.sum(1)),np.linalg.norm(N["fc1_w"].sum(1)))
obj0=TensorCompression()
r=obj0.evaluate(x,True)
C=r["U"]@obj0.iQ
for name,G in [("full",Gfull),("covariance",Gcov)]:
    v=np.diag(C@G@C.T)
    print(name,"candidate standardized variance quantiles",np.quantile(v,[0,.1,.5,.9,1]))
for P in [10,16,24]:
    obj=TensorCompression(P=P)
    start=time.time()
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*(28*128)+[(-1,1.5)]*28,
                    options={"maxiter":1600,"ftol":1e-11,"gtol":1e-6,"maxcor":20})
    r=obj.save(result.x,f"/work/tensor_p{P}.npz")
    np.save(f"/work/tensor_p{P}_params.npy",result.x)
    print("P",P,"seconds",round(time.time()-start,2),"objective",r["value"],
          "relative first 6",r["relative"][:6],"tail error",r["errors"][6:].sum(),
          "B norm",r["normB"],"t range",np.quantile(r["t"],[0,.5,1]))
