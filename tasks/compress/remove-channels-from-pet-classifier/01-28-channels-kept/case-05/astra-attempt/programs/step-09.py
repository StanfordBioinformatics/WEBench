# WHY: Reduce initialization dependence of the fixed weight-only objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from spatial_decompose import SpatialDecomposition
m=SpatialDecomposition(degree=20,local_fraction=.25)
bestz=np.load("/work/answer_z.npy")
bestloss=m.evaluate(bestz,True)[0]
for seed in [2,3,4]:
    z=np.r_[m.base.cluster_start(seed),np.full(28,m.base.t0)]
    start=time.time()
    result=minimize(m.evaluate,z,jac=True,method="L-BFGS-B",
                    bounds=[(None,None)]*3584+[(-1.25,2.5)]*28,
                    options={"maxiter":1100,"ftol":2e-11,"gtol":2e-6,"maxcor":25})
    loss,errors=m.save(result.x,f"/work/spatial_seed{seed}.npz")
    np.save(f"/work/spatial_seed{seed}_z.npy",result.x)
    print("Seed",seed,"iterations",result.nit,"seconds",round(time.time()-start,1),
          "loss",loss,"errors",errors,flush=True)
    if loss<bestloss:
        bestloss=loss;bestz=result.x.copy()
        m.save(bestz,"/work/answer.npz")
        np.save("/work/answer_z.npy",bestz)
        open("/work/chosen_design.txt","w").write(f"spatial_seed{seed}")
print("Final weight-objective choice:",open("/work/chosen_design.txt").read(),bestloss)
loss,U,t,V,mc,errors=m.evaluate(bestz,True)
print("Geometry error fractions:",errors/m.energies)
a=np.load("/work/answer.npz")
for k in a.files:
    print(k,a[k].shape,a[k].dtype,"max_abs",np.abs(a[k]).max(),"norm",np.linalg.norm(a[k]))
