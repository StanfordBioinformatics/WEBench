# WHY: Optimize the explicitly defined weight-tensor kernel objective, with no behavioral data.
import numpy as np, sys, shutil, time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from geometry_refine import WeightGeometry,pack
shutil.copyfile("/work/answer.npz","/work/quadratic_design.npz")
obj=WeightGeometry()
starts=[
    ("quadratic","/work/quadratic_design.npz"),
    ("ordinary_svd","/work/plain_svd.npz"),
    ("weighted_svd","/work/weighted_svd.npz")
]
best=None
for name,path in starts:
    x0=pack(path)
    counter=[0]; start=time.time()
    def fun(x):
        val,g=obj.objective(x)
        counter[0]+=1
        if counter[0]%100==0:
            print(name,"evaluation",counter[0],"weight objective",val,
                  "gradient norm",np.linalg.norm(g),flush=True)
        return val,g
    result=minimize(fun,x0,method="L-BFGS-B",jac=True,
                    options={"maxiter":700,"maxcor":25,"maxls":35,
                             "ftol":1e-11,"gtol":2e-7})
    x=result.x
    A=x[:768].reshape(128,6); B=x[768:1536].reshape(6,128); bp=x[1536:]
    U,s,Vt=np.linalg.svd(A@B,full_matrices=False)
    A=U[:,:6]*np.sqrt(s[:6]); B=np.sqrt(s[:6])[:,None]*Vt[:6]
    np.savez("/work/kernel_"+name+".npz",A=A,B=B,b2p=bp)
    val=obj.objective(np.r_[A.ravel(),B.ravel(),bp],False)
    print("finished",name,"objective",val,"iterations",result.nit,
          "seconds",round(time.time()-start,2),"status",result.message,flush=True)
    if best is None or val<best[0]:
        best=(val,name,A,B,bp)
val,name,A,B,bp=best
np.savez("/work/answer.npz",A=A.astype(np.float64),B=B.astype(np.float64),
         b2p=bp.astype(np.float64))
print("SELECTED BY WEIGHT-KERNEL OBJECTIVE ONLY:",name,val)
print("factor norms",np.linalg.norm(A),np.linalg.norm(B),
      "bias norm",np.linalg.norm(bp))
