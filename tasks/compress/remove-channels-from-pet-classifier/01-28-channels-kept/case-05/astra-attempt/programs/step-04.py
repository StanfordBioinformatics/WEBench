# WHY: Refine the weight-only tensor factorization, including convolution thresholds.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
from decompose import WeightDecomposition
import numpy as np
from scipy.optimize import minimize
m=WeightDecomposition(degree=20)
rng=np.random.default_rng(1)
z=np.r_[np.load("/work/tensor_pairs_z.npy"),np.full(28,m.t0)]
d=rng.normal(size=z.size);d/=np.linalg.norm(d)
f,g=m.evaluate(z,True); eps=1e-5
print("Free-threshold gradient:",(m.evaluate(z+eps*d,True)[0]-m.evaluate(z-eps*d,True)[0])/(2*eps),g@d)
results=[]
for name in ["pairs","cluster1"]:
    z=np.r_[np.load("/work/tensor_"+name+"_z.npy"),np.full(28,m.t0)]
    result=minimize(lambda z:m.evaluate(z,True),z,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*(28*128)+[(-1.25,2.5)]*28,
                    options={"maxiter":1800,"ftol":1e-11,"gtol":2e-6,"maxcor":20})
    loss,errs=m.save(result.x,"/work/free_"+name+".npz",True)
    np.save("/work/free_"+name+"_z.npy",result.x)
    loss,U,t,V,_=m.evaluate(result.x,True,True)
    print(name,"iterations",result.nit,"tensor loss",loss,"thresholds",np.round(np.sort(t),3),
          "degree errors",np.round(errs,4),"FC norm",np.linalg.norm(V),flush=True)
    results.append((loss,name))
print("Best by weight-tensor error:",min(results))
