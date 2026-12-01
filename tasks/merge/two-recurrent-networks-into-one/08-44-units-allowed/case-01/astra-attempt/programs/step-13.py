# WHY: Optimize only a source-matrix/Lyapunov objective permitted by the weight-computation rule; no behavioral data are loaded.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from weight_reduction import objective,unpack
x=np.load("/work/reduction_initial.npy")
start=time.time(); count=[0]
def callback(x):
    count[0]+=1
    if count[0]%100==0:
        print("iteration",count[0],"weight objective",objective(x,False),"seconds",round(time.time()-start,1),flush=True)
res=minimize(objective,x,jac=True,method="L-BFGS-B",callback=callback,
             options={"maxiter":1800,"maxls":40,"maxcor":30,"ftol":1e-13,"gtol":1e-9})
print("optimizer",res.message,"iterations",res.nit,"evaluations",res.nfev,"time",time.time()-start)
print("matrix objective before/after",objective(x,False),res.fun)
a,B,d,H=unpack(res.x)
print("reduced spectral radius",np.max(np.abs(np.linalg.eigvals(a))))
np.savez("/work/refined12.npz",a=a,g=B,d=d,H=.01*H,objective=res.fun)
np.save("/work/refined_vector.npy",res.x)
