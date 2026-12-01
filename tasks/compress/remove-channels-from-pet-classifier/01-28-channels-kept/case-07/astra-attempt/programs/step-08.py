# WHY: Check and minimize the robust parameter objective; no inputs or network activations are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from robust_design import RobustProblem
p=RobustProblem(degree=8)
a=np.load("/work/opt_greedy_shift.npz")
x=a["x"]
start=time.time()
f,g=p.evaluate(x)
print("initial robust error",f,"evaluation seconds",time.time()-start)
rng=np.random.default_rng(2806)
ids=list(rng.choice(28*128,6,replace=False))+[28*128+i for i in (0,9,20)]
errors=[]
for i in ids:
    xp=x.copy();xm=x.copy();xp[i]+=1e-5;xm[i]-=1e-5
    fd=(p.evaluate(xp,gradient=False)-p.evaluate(xm,gradient=False))/2e-5
    errors.append(abs(fd-g[i]))
print("gradient max absolute error",max(errors))
assert max(errors)<1e-6
for init in ("greedy_shift","pair_shift"):
    x=np.load("/work/opt_"+init+".npz")["x"]
    start=time.time()
    steps=[0]
    def callback(xk):
        steps[0]+=1
        if steps[0]%100==0:
            print(init,"iteration",steps[0],"seconds",round(time.time()-start,1),flush=True)
    result=minimize(lambda z:p.evaluate(z),x,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*(28*128)+[(-1.5,1.5)]*28,
                    callback=callback,
                    options={"maxiter":550,"ftol":3e-10,"gtol":3e-7,"maxcor":20})
    name="robust_"+init
    np.savez("/work/opt_"+name+".npz",x=result.x,loss=result.fun,iterations=result.nit)
    p.save_candidate("/work/"+name+".npz",result.x)
    print(name,"error",result.fun,"iterations",result.nit,"seconds",time.time()-start,
          "offset quantiles",np.quantile(result.x[-28:],[0,.25,.5,.75,1]),flush=True)
